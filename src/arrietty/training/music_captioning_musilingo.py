"""Offline MusiLingo captioning and LoRA training.

The upstream HF wrapper constructs MERT and Vicuna with nested online loads.
The release shards already contain both models, so construct their architectures
from local configs and restore the tensors directly instead.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.training.music_captioning_native import ADAPTER_IDENTITY, _waveform, caption_load_precision

_DEFAULT_QUESTION = "Describe the music."
_MERT_CODE = {
    "configuration_MERT.py": "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03",
    "modeling_MERT.py": "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c",
}
_MERT_MAP = {"AutoConfig": "configuration_MERT.MERTConfig", "AutoModel": "modeling_MERT.MERTModel"}


def _json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read MusiLingo configuration at {path}.") from exc


def musilingo_checkpoint(config):
    root = Path(config.music_captioning.native_checkpoint or
                config.trainer.checkpoints_dir / config.trainer.model_variant)
    required = ("config.json", "model.safetensors.index.json", "mert/config.json", "mert/configuration_MERT.py",
                "mert/modeling_MERT.py", "mert/preprocessor_config.json", "vicuna/config.json",
                "vicuna/tokenizer.model")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ConfigError(f"Expected local MusiLingo assets at {root}: {', '.join(missing)}.")
    index = _json(root / "model.safetensors.index.json")
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ConfigError(f"Invalid MusiLingo safetensors index at {root}.")
    if any(not isinstance(key, str) or not isinstance(shard, str) for key, shard in weights.items()):
        raise ConfigError(f"Invalid MusiLingo safetensors index at {root}.")
    shards = set(weights.values())
    if any(not isinstance(name, str) or Path(name).name != name or not (root / name).is_file() for name in shards):
        raise ConfigError(f"MusiLingo weight shards are missing or invalid at {root}.")
    if (not all(any(key.startswith(prefix) for key in weights) for prefix in
                ("model.audio_encoder.", "model.llama_model.")) or
            not {"model.llama_proj.weight", "model.llama_proj.bias"}.issubset(weights)):
        raise ConfigError(f"MusiLingo safetensors index is missing a component at {root}.")
    return root


def _load_options(config):
    import torch

    device = str(config.trainer.device)
    precision = caption_load_precision(config)
    if precision in {"int8", "nf4_4bit"} and not device.startswith("cuda"):
        raise ConfigError("Native int8 and NF4 captioning require a CUDA device.")
    dtype = torch.float32 if device == "cpu" else torch.float16 if precision == "fp16" else torch.bfloat16
    return {"device": device, "dtype": dtype, "precision": precision}


def _quantize_layers(model, load):
    """Prepare empty Vicuna linear layers for per-tensor bitsandbytes loading."""
    import bitsandbytes as bnb
    from torch import nn

    for name, layer in list(model.named_modules()):
        if not isinstance(layer, nn.Linear) or name == "lm_head":
            continue
        parent, _, child = name.rpartition(".")
        if load["precision"] == "int8":
            quant = bnb.nn.Linear8bitLt(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                       has_fp16_weights=False, device="meta")
        else:
            quant = bnb.nn.Linear4bit(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                      compute_dtype=load["dtype"], compress_statistics=True, quant_type="nf4",
                                      device="meta")
        setattr(model.get_submodule(parent), child, quant)
    model.is_loaded_in_8bit = load["precision"] == "int8"
    model.is_loaded_in_4bit = load["precision"] == "nf4_4bit"


def _restore_release(root, model, encoder, projector, load):
    import torch
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open

    index = _json(root / "model.safetensors.index.json")
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ConfigError("Invalid MusiLingo safetensors index.")
    modules = {"audio_encoder": encoder, "llama_model": model, "llama_proj": projector}
    available = {name: set(module.state_dict()) for name, module in modules.items()}
    required = {name: set(dict(module.named_parameters())) for name, module in modules.items()}
    grouped = defaultdict(list)
    for key, shard in weights.items():
        if not isinstance(key, str) or not isinstance(shard, str) or Path(shard).name != shard:
            raise ConfigError("Invalid MusiLingo safetensors index entry.")
        parts = key.split(".", 2)
        if len(parts) != 3 or parts[0] != "model" or parts[1] not in modules:
            raise ConfigError(f"Unexpected MusiLingo tensor: {key}.")
        name, local = parts[1:]
        # Older HuBERT saves weight norm under weight_g / weight_v.
        if local not in available[name] and local.endswith((".weight_g", ".weight_v")):
            local = local[:-len("weight_g")] + ("parametrizations.weight.original0"
                                                   if local.endswith("weight_g")
                                                   else "parametrizations.weight.original1")
        if local not in available[name]:
            # RoPE is derived from the config by newer Transformers versions.
            if name == "llama_model" and local.endswith(".rotary_emb.inv_freq"):
                continue
            raise ConfigError(f"Unexpected MusiLingo tensor: {key}.")
        grouped[shard].append((key, name, local))
        required[name].discard(local)
    if getattr(model.config, "tie_word_embeddings", False):
        # The checkpoint may omit a tied output head.
        required["llama_model"].discard("lm_head.weight")
    missing = [f"{name}.{key}" for name, keys in required.items() for key in sorted(keys)]
    if missing:
        raise ConfigError(f"MusiLingo checkpoint is missing tensors: {', '.join(missing[:8])}.")

    for shard, entries in grouped.items():
        path = root / shard
        if not path.is_file():
            raise ConfigError(f"Missing MusiLingo weight shard: {path}.")
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for key, name, local in entries:
                if key not in keys:
                    raise ConfigError(f"MusiLingo shard {path} is missing tensor {key}.")
                module = modules[name]
                value = handle.get_tensor(key)
                dtype = load["dtype"] if name == "llama_model" else torch.float32
                if name == "llama_model" and load["precision"] in {"int8", "nf4_4bit"}:
                    import bitsandbytes as bnb

                    parent, _, leaf = local.rpartition(".")
                    layer = module.get_submodule(parent)
                    if leaf == "weight" and isinstance(layer, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
                        value = value.to(dtype=dtype).contiguous()
                        if load["precision"] == "int8":
                            layer.weight = bnb.nn.Int8Params(value, requires_grad=False,
                                                              has_fp16_weights=False).to(load["device"])
                        else:
                            layer.weight = bnb.nn.Params4bit(value, requires_grad=False, quant_type="nf4",
                                                              compress_statistics=True).to(load["device"])
                        continue
                set_module_tensor_to_device(module, local, load["device"], value=value,
                                            dtype=dtype if torch.is_floating_point(value) else None)
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
    # Constructors may create non-persistent buffers not represented in the release.
    for module in modules.values():
        for name, value in module.named_buffers():
            if value.device.type != "meta":
                set_module_tensor_to_device(module, name, load["device"])


class _SentencePieceTokenizerAdapter:
    """Minimal SentencePiece fallback for Transformers 5 where LlamaTokenizer expects JSON/tiktoken."""

    def __init__(self, model_path: Path) -> None:
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_file=str(model_path))
        self.bos_token_id = int(self._sp.bos_id())
        self.eos_token_id = int(self._sp.eos_id())
        self.eos_token = self._sp.id_to_piece(self.eos_token_id) if self.eos_token_id >= 0 else "</s>"
        self.pad_token = self.eos_token

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ):
        from types import SimpleNamespace
        import torch

        ids = list(self._sp.encode(text, out_type=int))
        if add_special_tokens and self.bos_token_id >= 0:
            ids = [self.bos_token_id, *ids]
        if truncation and max_length is not None and len(ids) > int(max_length):
            ids = ids[: int(max_length)]
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids, *, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        token_ids = [int(i) for i in ids]
        if skip_special_tokens:
            specials = {self.bos_token_id, self.eos_token_id, int(self._sp.pad_id())}
            token_ids = [i for i in token_ids if i >= 0 and i not in specials]
        return self._sp.decode(token_ids)


def _load_components(config, checkpoint, load):
    import torch
    from accelerate import init_empty_weights
    from transformers import (AutoConfig, AutoModel, LlamaConfig, LlamaForCausalLM, LlamaTokenizer,
                              Wav2Vec2FeatureExtractor)

    release = _json(checkpoint / "config.json")
    if not isinstance(release, dict) or release.get("model_type") != "musilingo":
        raise ConfigError(f"Not a MusiLingo release: {checkpoint}.")
    mert = checkpoint / "mert"
    mert_config = _json(mert / "config.json")
    if not isinstance(mert_config, dict) or mert_config.get("auto_map") != _MERT_MAP:
        raise ConfigError("MusiLingo requires the reviewed MERT-v1-330M architecture config.")
    for name, digest in _MERT_CODE.items():
        path = mert / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ConfigError(f"MERT code is missing or differs from the reviewed snapshot: {path}.")
    encoder_config = AutoConfig.from_pretrained(str(mert), trust_remote_code=True, local_files_only=True)
    encoder_config.output_hidden_states = True
    llama_config = LlamaConfig.from_pretrained(str(checkpoint / "vicuna"), local_files_only=True)
    # Released MusiLingo checkpoints extend Vicuna's 32000-token embedding table (e.g. 32001).
    try:
        from safetensors import safe_open
        idx_path = checkpoint / "model.safetensors.index.json"
        embed_key = "model.llama_model.model.embed_tokens.weight"
        shard_file = None
        if idx_path.is_file():
            wmap = _json(idx_path).get("weight_map", {})
            if embed_key in wmap:
                shard_file = checkpoint / wmap[embed_key]
        elif (checkpoint / "model.safetensors").is_file():
            shard_file = checkpoint / "model.safetensors"
        if shard_file is not None and shard_file.is_file():
            with safe_open(str(shard_file), framework="pt", device="cpu") as sf:
                if embed_key in sf.keys():
                    ckpt_vocab = int(sf.get_slice(embed_key).get_shape()[0])
                    if ckpt_vocab != int(llama_config.vocab_size):
                        llama_config.vocab_size = ckpt_vocab
    except Exception:
        pass
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(mert), local_files_only=True)
    vicuna_dir = checkpoint / "vicuna"
    try:
        tokenizer = LlamaTokenizer.from_pretrained(str(vicuna_dir), local_files_only=True)
    except Exception:
        sp_path = vicuna_dir / "tokenizer.model"
        if not sp_path.is_file():
            raise
        tokenizer = _SentencePieceTokenizerAdapter(sp_path)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    with init_empty_weights(include_buffers=False):
        encoder = AutoModel.from_config(encoder_config, trust_remote_code=True)
        model = LlamaForCausalLM(llama_config)
        projector = torch.nn.Linear(encoder_config.hidden_size, llama_config.hidden_size)
    if load["precision"] in {"int8", "nf4_4bit"}:
        _quantize_layers(model, load)
    _restore_release(checkpoint, model, encoder, projector, load)
    encoder.requires_grad_(False).eval()
    projector.requires_grad_(False).eval()
    return model, tokenizer, encoder, extractor, projector, release


def _load_adapter(model, config, *, training):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    model.requires_grad_(False)
    if training:
        if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = get_peft_model(model, LoraConfig(
            r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM",
        ))
    elif config.eval.adapter_path is not None:
        adapter = Path(config.eval.adapter_path)
        if adapter.is_file():
            adapter = adapter.parent
        identity = _json(adapter / ADAPTER_IDENTITY)
        if identity != {"backend": config.trainer.backend, "variant": config.trainer.model_variant}:
            raise ConfigError("Native music captioning adapter model mismatch.")
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.train(training)
    return model


class MusiLingoCaptioner:
    def __init__(self, config, *, training=False):
        self.backend = config.trainer.backend
        self.variant = config.trainer.model_variant
        load = _load_options(config)
        model, self.tokenizer, self.encoder, self.extractor, self.projector, release = _load_components(
            config, musilingo_checkpoint(config), load,
        )
        self.model = _load_adapter(model, config, training=training)
        self.device = load["device"]
        self.question = getattr(config.music_captioning, "question", None) or _DEFAULT_QUESTION
        self.prompt_template = release.get("prompt_template", "###Human: {} ###Assistant: ")
        self.end_sym = release.get("end_sym", "\n")
        self.max_train_tokens = int(release.get("max_txt_len", 32))
        self.context_limit = int(getattr(model.config, "max_position_embeddings", 2048))

    def _encode_audio(self, path, window):
        import torch
        from torch.nn import functional as F

        # Bounded encoder calls permit full songs. Attention cannot cross a 30 s
        # boundary, so this differs from an unbounded one-shot MERT forward pass.
        # Preserve upstream 325-frame pooling across those boundaries.
        pooled, remainder = [], None
        step = max(1, round(30 * window.rate))
        from arrietty.music_captioning import AudioWindow

        with torch.no_grad():
            for start in range(window.start, window.end, step):
                part = AudioWindow(start, min(start + step, window.end), window.rate)
                samples = _waveform(path, part, self.extractor.sampling_rate)
                values = self.extractor(samples, sampling_rate=self.extractor.sampling_rate,
                                        return_tensors="pt")["input_values"].to(self.device)
                # The HuBERT convolution stack requires at least 400 input samples.
                if values.shape[-1] < 400:
                    values = F.pad(values, (0, 400 - values.shape[-1]))
                encoder_out = self.encoder(input_values=values, output_hidden_states=True)
                hidden = getattr(encoder_out, "hidden_states", None)
                if hidden:
                    features = torch.stack(hidden).mean(dim=0)
                else:
                    features = encoder_out.last_hidden_state
                if remainder is not None:
                    features = torch.cat((remainder, features), dim=1)
                count = features.shape[1] // 325
                if count:
                    pooled.append(features[:, :count * 325].reshape(features.shape[0], count, 325, -1).mean(2))
                    if sum(item.shape[1] for item in pooled) >= self.context_limit:
                        raise ConfigError("MusiLingo audio exceeds the Vicuna context limit.")
                remainder = features[:, count * 325:]
            if remainder is not None and remainder.shape[1]:
                pooled.append(remainder.mean(dim=1, keepdim=True))
            if not pooled:
                raise ConfigError("Cannot encode an empty MusiLingo audio window.")
            return self.projector(torch.cat(pooled, dim=1)).to(self.model.get_input_embeddings().weight)

    def _prefix(self, path, window):
        import torch

        audio = self._encode_audio(path, window)
        instruction = f"<Audio><AudioHere></Audio> {self.question}"
        try:
            prompt = self.prompt_template.format(instruction)
            before, after = prompt.split("<AudioHere>")
        except (ValueError, KeyError, IndexError) as exc:
            raise ConfigError("Invalid MusiLingo prompt template.") from exc
        embedding = self.model.get_input_embeddings()
        bos = torch.tensor([[self.tokenizer.bos_token_id]], device=self.device)
        left = self.tokenizer(before, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        right = self.tokenizer(after, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        return torch.cat((embedding(bos), embedding(left), audio, embedding(right)), dim=1)

    def annotate(self, path, window):
        import torch

        with torch.inference_mode():
            inputs = self._prefix(path, window)
            available = self.context_limit - inputs.shape[1]
            if available <= 0:
                raise ConfigError("MusiLingo audio and question exceed the Vicuna context limit.")
            mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device)
            ids = self.model.generate(inputs_embeds=inputs, attention_mask=mask,
                                      max_new_tokens=min(300, available), do_sample=False, num_beams=1)
            return self.tokenizer.decode(ids[0], skip_special_tokens=True).split("###", 1)[0].split(
                "Assistant:")[-1].strip()

    def loss(self, path, window, target):
        import torch

        prefix = self._prefix(path, window)
        caption = target.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ConfigError("MusiLingo training requires a nonempty caption.")
        tokens = self.tokenizer(caption + self.end_sym, return_tensors="pt", add_special_tokens=False,
                                truncation=True, max_length=self.max_train_tokens).input_ids.to(self.device)
        if tokens.shape[1] == 0 or prefix.shape[1] + tokens.shape[1] > self.context_limit:
            raise ConfigError("MusiLingo caption is empty or exceeds the Vicuna context limit.")
        inputs = torch.cat((prefix, self.model.get_input_embeddings()(tokens)), dim=1)
        labels = torch.cat((torch.full(prefix.shape[:2], -100, dtype=torch.long, device=self.device), tokens), dim=1)
        mask = torch.ones(labels.shape, dtype=torch.long, device=self.device)
        return self.model(inputs_embeds=inputs, attention_mask=mask, labels=labels, use_cache=False).loss
