"""Model-specific audio frontends for local music captioning checkpoints."""
from __future__ import annotations

import json
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from threading import Lock

from arrietty.config_base import ConfigError
from arrietty.training.music_captioning_classic import _audio_tensor, _chunks

_VENDOR_IMPORT_LOCK = Lock()


def _vendor_import(source, *names):
    from transformers import modeling_utils, pytorch_utils

    with _VENDOR_IMPORT_LOCK:
        # Older released Q-Former code imports these from their pre-move location.
        aliases = ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer")
        missing = [name for name in aliases if not hasattr(modeling_utils, name)]
        for name in missing:
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
        sys.path.insert(0, str(source))
        try:
            return [import_module(name) for name in names]
        except ImportError as exc:
            raise ConfigError(f"Unable to load native captioning code from {source}: {exc}") from exc
        finally:
            sys.path.pop(0)
            for name in missing:
                delattr(modeling_utils, name)


def _tokens(tokenizer, text, device, **kwargs):
    return tokenizer(text, return_tensors="pt", **kwargs).input_ids.to(device)


class ClassicModel:
    def __init__(self, model, tokenizer, encode, *, max_tokens, causal=False):
        self.model = model
        self.tokenizer = tokenizer
        self.encode = encode
        self.max_tokens = max_tokens
        self.causal = causal

    def caption(self, model, path, window):
        import torch

        inputs, details = self.encode(path, window)
        inputs = inputs.to(model.get_input_embeddings().weight)
        mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device)
        _cfg = getattr(model, "config", None)
        _gen_cfg = getattr(model, "generation_config", None)
        if _cfg is not None and _gen_cfg is not None:
            _non_default_fn = getattr(_cfg, "_get_non_default_generation_parameters", None)
            _bad_keys = set(_non_default_fn().keys()) if callable(_non_default_fn) else set()
            _bad_keys.update((
                "repetition_penalty",
                "length_penalty",
                "no_repeat_ngram_size",
                "num_beams",
                "early_stopping",
                "do_sample",
                "temperature",
                "top_k",
                "top_p",
            ))
            _cfg_dict = getattr(_cfg, "__dict__", {})
            for _k in _bad_keys:
                if _k in _cfg_dict:
                    _val = _cfg_dict.get(_k)
                    try:
                        if _val is not None:
                            setattr(_gen_cfg, _k, _val)
                        delattr(_cfg, _k)
                    except Exception:
                        pass
        ids = model.generate(inputs_embeds=inputs, attention_mask=mask, max_new_tokens=self.max_tokens,
                             do_sample=False, num_beams=1)
        answer = self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
        if details:
            from arrietty.music_captioning import decode_annotation

            return {"raw_text": answer, **decode_annotation(answer, "sonicverse_base"),
                    "task_logits": {key: value.float().flatten().tolist() for key, value in details.items()}}
        return answer

    def loss(self, model, path, window, text):
        import torch

        inputs, _ = self.encode(path, window)
        inputs = inputs.to(model.get_input_embeddings().weight)
        tokens = _tokens(self.tokenizer, text, inputs.device, truncation=True, max_length=self.max_tokens,
                         add_special_tokens=not self.causal)
        if self.causal:
            tokens = torch.cat((tokens, tokens.new_full((1, 1), self.tokenizer.eos_token_id)), dim=1)
            targets = torch.cat((tokens.new_full(inputs.shape[:2], -100), tokens), dim=1)
            inputs = torch.cat((inputs, model.get_input_embeddings()(tokens)), dim=1)
        else:
            targets = tokens
        mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=inputs.device)
        return model(inputs_embeds=inputs, attention_mask=mask, labels=targets, use_cache=False).loss


def _load_sonicverse(root, load, config):
    import torch
    from peft import PeftModel
    from torch.nn import functional as F
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, Wav2Vec2FeatureExtractor

    source = config.trainer.vendor_repo or root / "SonicVerse"
    projector_path = source / "sonicverse" / "modalities" / "multi_task_projector_shared.py"
    if not projector_path.is_file():
        raise ConfigError(f"Expected SonicVerse projector source at {projector_path}.")
    spec = spec_from_file_location("_arrietty_sonicverse_projector", projector_path)
    if spec is None or spec.loader is None:
        raise ConfigError(f"Cannot import SonicVerse projector at {projector_path}.")
    projector_module = module_from_spec(spec)
    spec.loader.exec_module(projector_module)
    device = load["device_map"][""]
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(root / "mert", local_files_only=True)
    mert = AutoModel.from_pretrained(root / "mert", local_files_only=True, trust_remote_code=True).to(device).eval()
    mert.config.output_hidden_states = True
    base = AutoModelForCausalLM.from_pretrained(root / "mistral", **load)
    projector = projector_module.MultiTaskSharedModel(json.loads((root / "tasks.json").read_text(encoding="utf-8")))
    weights = torch.load(root / "non_lora_trainables.bin", map_location="cpu", weights_only=True)
    projector.load_state_dict({key.split("audio_mert_lmm_projector.", 1)[1]: value
                               for key, value in weights.items() if "audio_mert_lmm_projector." in key})
    projector.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(root / "mistral", use_fast=False, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    model = PeftModel.from_pretrained(base, root, local_files_only=True)

    def encode(path, window):
        sample_rate = extractor.sampling_rate
        samples = _audio_tensor(path, window, sample_rate, "cpu", length=10 * sample_rate).squeeze(0).numpy()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Describe the music. After the caption, use labeled lines for key, vocals, "
                                         "instruments, mood and genre when identifiable. <sound>"}], tokenize=False,
        )
        left, right = prompt.split("<sound>")
        start = _tokens(tokenizer, left, device, add_special_tokens=False)
        end = _tokens(tokenizer, right, device, add_special_tokens=False)
        features = extractor(samples, sampling_rate=sample_rate, return_tensors="pt").to(device)
        embed = base.get_input_embeddings()
        with torch.no_grad():
            captured_hs: list[torch.Tensor] = []
            handles = []
            encoder_layers = getattr(getattr(mert, "encoder", None), "layers", None)
            if encoder_layers:
                def _cap_in(_mod, inp):
                    if inp and isinstance(inp[0], torch.Tensor):
                        captured_hs.append(inp[0])

                def _cap_out(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor):
                        captured_hs.append(t)

                handles.append(encoder_layers[0].register_forward_pre_hook(_cap_in))
                for _layer in encoder_layers:
                    handles.append(_layer.register_forward_hook(_cap_out))
            try:
                mert_out = mert(**features, output_hidden_states=True)
            finally:
                for _h in handles:
                    _h.remove()
            hidden = getattr(mert_out, "hidden_states", None)
            if hidden is None and captured_hs:
                hidden = tuple(captured_hs)
            if hidden is None:
                raise ConfigError("MERT failed to return hidden states for SonicVerse projector.")
            layers = torch.stack([state[0] for state in hidden])
            # The released projector uses MERT's 13-layer tensor with 760 time positions.
            outputs = projector(F.pad(layers, (0, 0, 0, 760 - layers.shape[1])))
            projected = outputs.pop("projectors").to(embed.weight)
            embeddings = torch.cat((embed(start), projected, embed(end)), dim=1)
        return embeddings, outputs

    return ClassicModel(model, tokenizer, encode, max_tokens=384, causal=True)


def _ensure_transformers_prune_compat():
    import torch
    import transformers.pytorch_utils as _tf_pu

    if not hasattr(_tf_pu, "find_pruneable_heads_and_indices"):
        def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[head] = 0
            mask = mask.view(-1).contiguous().eq(1)
            index = torch.arange(len(mask))[mask].long()
            return heads, index

        _tf_pu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices
    if not hasattr(_tf_pu, "prune_linear_layer"):
        def _prune_linear_layer(layer, index, dim=0):
            index = index.to(layer.weight.device)
            w = layer.weight.index_select(dim, index).clone().detach()
            b = None if layer.bias is None else (
                layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()
            )
            new_size = list(layer.weight.size())
            new_size[dim] = len(index)
            new_layer = torch.nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)
            new_layer.weight.requires_grad = False
            new_layer.weight.copy_(w.contiguous())
            new_layer.weight.requires_grad = True
            if layer.bias is not None and b is not None:
                new_layer.bias.requires_grad = False
                new_layer.bias.copy_(b.contiguous())
                new_layer.bias.requires_grad = True
            return new_layer

        _tf_pu.prune_linear_layer = _prune_linear_layer
    from transformers import PreTrainedModel

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}
    if not hasattr(PreTrainedModel, "invert_attention_mask"):
        def _invert_attention_mask(self, encoder_attention_mask):
            if encoder_attention_mask.dim() == 3:
                extended = encoder_attention_mask[:, None, :, :]
            elif encoder_attention_mask.dim() == 2:
                extended = encoder_attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Wrong shape for encoder_attention_mask: {encoder_attention_mask.shape}")
            dtype = getattr(self, "dtype", torch.float32)
            extended = extended.to(dtype=dtype)
            return (1.0 - extended) * torch.finfo(dtype).min

        PreTrainedModel.invert_attention_mask = _invert_attention_mask
    if not hasattr(PreTrainedModel, "get_extended_attention_mask"):
        def _get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            if dtype is None:
                dtype = getattr(self, "dtype", torch.float32)
            if attention_mask.dim() == 3:
                extended = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:
                if getattr(self.config, "is_decoder", False):
                    bsz, seq_len = input_shape
                    seq_ids = torch.arange(seq_len, device=attention_mask.device)
                    causal = seq_ids[None, None, :].repeat(bsz, seq_len, 1) <= seq_ids[None, :, None]
                    causal = causal.to(attention_mask.dtype)
                    if causal.shape[1] < attention_mask.shape[1]:
                        prefix = attention_mask.shape[1] - causal.shape[1]
                        causal = torch.cat(
                            [torch.ones((bsz, seq_len, prefix), device=attention_mask.device, dtype=causal.dtype), causal],
                            dim=-1,
                        )
                    extended = causal[:, None, :, :] * attention_mask[:, None, None, :]
                else:
                    extended = attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Wrong shape for attention_mask: {attention_mask.shape}")
            extended = extended.to(dtype=dtype)
            return (1.0 - extended) * torch.finfo(dtype).min

        PreTrainedModel.get_extended_attention_mask = _get_extended_attention_mask
    if not hasattr(PreTrainedModel, "get_head_mask"):
        def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            if is_attention_chunked:
                head_mask = head_mask.unsqueeze(-1)
            return head_mask.to(dtype=getattr(self, "dtype", torch.float32))

        PreTrainedModel.get_head_mask = _get_head_mask
    if "transformers.utils.model_parallel_utils" not in sys.modules:
        import importlib.util as _ilu
        import types as _types

        if _ilu.find_spec("transformers.utils.model_parallel_utils") is None:
            _mpu = _types.ModuleType("transformers.utils.model_parallel_utils")
            _mpu.assert_device_map = lambda device_map, num_blocks: None
            _mpu.get_device_map = lambda n_layers, devices: {
                d: list(range(n_layers)) for d in (devices[:1] if devices else [0])
            }
            sys.modules["transformers.utils.model_parallel_utils"] = _mpu


def _load_futga(root, load, config):
    import torch
    from peft import LoraConfig, get_peft_model
    from torch import nn
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

    _ensure_transformers_prune_compat()
    vendor = config.trainer.vendor_repo or root / "SALMONN"
    if (vendor / "beats" / "BEATs.py").is_file():
        beats_module, qformer = _vendor_import(vendor, "beats.BEATs", "qformer.Qformer")
    else:
        py_files = list(vendor.rglob("*.py")) if vendor.is_dir() else []
        beats_file = next((p for p in py_files if p.name.lower() == "beats.py"), None)
        qformer_file = next((p for p in py_files if p.name.lower() == "qformer.py"), None)
        if beats_file is not None and qformer_file is not None:
            beats_root = beats_file.parent.parent if beats_file.parent.name.lower() == "beats" else beats_file.parent
            beats_mod = f"{beats_file.parent.name}.{beats_file.stem}" if beats_file.parent.name.lower() == "beats" else beats_file.stem
            qformer_root = qformer_file.parent.parent if qformer_file.parent.name.lower() == "qformer" else qformer_file.parent
            qformer_mod = f"{qformer_file.parent.name}.{qformer_file.stem}" if qformer_file.parent.name.lower() == "qformer" else qformer_file.stem
            (beats_module,) = _vendor_import(beats_root, beats_mod)
            (qformer,) = _vendor_import(qformer_root, qformer_mod)
        else:
            beats_module, qformer = _vendor_import(vendor, "beats.BEATs", "qformer.Qformer")
    device, dtype = load["device_map"][""], load["torch_dtype"]
    feature_extractor = WhisperFeatureExtractor.from_pretrained(root / "whisper", local_files_only=True)
    speech_encoder = WhisperModel.from_pretrained(root / "whisper", local_files_only=True).encoder.to(device).eval()
    # The publisher packages a trusted BEATs config object with its tensors.
    beats_state = torch.load(root / "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
                             map_location="cpu", weights_only=False)
    beats = beats_module.BEATs(beats_module.BEATsConfig(beats_state["cfg"]))
    beats.load_state_dict(beats_state["model"])
    beats.to(device).eval()
    bert = qformer.BertConfig()
    bert.num_hidden_layers = 2
    bert.encoder_width = speech_encoder.config.d_model + beats.cfg.encoder_embed_dim
    bert.add_cross_attention = True
    bert.cross_attention_freq = 1
    bert.query_length = 1
    try:
        tokenizer = AutoTokenizer.from_pretrained(root / "vicuna", local_files_only=True, use_fast=False)
    except Exception:
        spm_path = root / "vicuna" / "tokenizer.model"
        if not spm_path.is_file():
            raise
        from types import SimpleNamespace
        import sentencepiece as spm

        class _SentencePieceTokenizerCompat:
            def __init__(self, model_file):
                self._sp = spm.SentencePieceProcessor(model_file=str(model_file))
                self.bos_token_id = self._sp.bos_id() if self._sp.bos_id() >= 0 else 1
                self.eos_token_id = self._sp.eos_id() if self._sp.eos_id() >= 0 else 2
                self.pad_token_id = self._sp.pad_id() if self._sp.pad_id() >= 0 else self.eos_token_id

            def __call__(self, text, return_tensors=None, truncation=False, max_length=None, add_special_tokens=True, **_kw):
                ids = list(self._sp.encode(str(text), out_type=int))
                if add_special_tokens and self.bos_token_id is not None and (not ids or ids[0] != self.bos_token_id):
                    ids = [self.bos_token_id, *ids]
                if truncation and max_length is not None:
                    ids = ids[: int(max_length)]
                return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

            def decode(self, token_ids, skip_special_tokens=True, **_kw):
                ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
                if skip_special_tokens:
                    special = {self.bos_token_id, self.eos_token_id, self.pad_token_id}
                    ids = [int(i) for i in ids if int(i) >= 0 and int(i) not in special]
                else:
                    ids = [int(i) for i in ids if int(i) >= 0]
                return self._sp.decode(ids)

        tokenizer = _SentencePieceTokenizerCompat(spm_path)
    llama = AutoModelForCausalLM.from_pretrained(root / "vicuna", **load)
    model = get_peft_model(llama, LoraConfig(r=8, lora_alpha=32, lora_dropout=0.1,
                                            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    frontend = nn.Module()
    frontend.ln_speech = nn.LayerNorm(speech_encoder.config.d_model)
    frontend.ln_audio = nn.LayerNorm(beats.cfg.encoder_embed_dim)
    frontend.speech_Qformer = qformer.BertLMHeadModel(config=bert)
    frontend.speech_query_tokens = nn.Parameter(torch.zeros(1, 1, bert.hidden_size))
    frontend.speech_llama_proj = nn.Linear(bert.hidden_size, llama.config.hidden_size)
    weights = torch.load(root / "salomnn_7b.bin", map_location="cpu", weights_only=True)
    weights = weights.get("model", weights)
    audio_weights = {key: value for key, value in weights.items() if key in frontend.state_dict()}
    # SALMONN saves only tuned parameters, leaving frozen Q-Former components at construction defaults.
    if "speech_llama_proj.weight" not in audio_weights or "speech_query_tokens" not in audio_weights:
        raise ConfigError("Missing FUTGA audio projection or query tokens in salomnn_7b.bin.")
    frontend.load_state_dict(audio_weights, strict=False)
    frontend.to(device).eval()
    lm_weights = {key.removeprefix("llama_model."): value for key, value in weights.items()
                  if key.startswith("llama_model.") and ".lora_" in key}
    if not lm_weights or set(lm_weights) - model.state_dict().keys():
        raise ConfigError("Unexpected FUTGA LoRA tensors in salomnn_7b.bin.")
    model.load_state_dict(lm_weights, strict=False)

    def encode(path, window):
        prefix = _tokens(tokenizer, "USER: <Speech>", device)
        suffix = _tokens(
            tokenizer, "</Speech> Describe the music and its functional segments. "
            "Give the start and end of each section as percentages of the song.\nASSISTANT:",
            device, add_special_tokens=False,
        )
        embed = model.get_input_embeddings()
        parts = []
        with torch.no_grad():
            for part in _chunks(window, 30):
                samples = _audio_tensor(path, part, 16000, "cpu")
                features = feature_extractor(samples[0].numpy(), sampling_rate=16000, return_tensors="pt")
                speech = speech_encoder(features.input_features.to(device)).last_hidden_state
                waveform = F.pad(samples, (0, max(0, 1600 - samples.shape[-1]))).to(device)
                audio, _ = beats.extract_features(waveform, padding_mask=torch.zeros_like(waveform, dtype=torch.bool),
                                                   feature_only=True)
                audio = F.pad(frontend.ln_audio(audio), (0, 0, 0, speech.shape[1] - audio.shape[1]))
                sequence = torch.cat((frontend.ln_speech(speech), audio), dim=-1)[0].split(17)
                real_frames = min(speech.shape[1], (samples.shape[-1] + 319) // 320)
                groups = sequence[:(real_frames + 16) // 17]
                chunks = torch.stack([F.pad(group, (0, 0, 0, 17 - group.shape[0])) for group in groups])
                query = frontend.speech_Qformer.bert(
                    query_embeds=frontend.speech_query_tokens.expand(len(groups), -1, -1),
                    encoder_hidden_states=chunks,
                    encoder_attention_mask=torch.ones(chunks.shape[:2], device=device, dtype=torch.long),
                    return_dict=True,
                )
                parts.append(frontend.speech_llama_proj(query.last_hidden_state).flatten(0, 1)[None].to(dtype))
        return torch.cat((embed(prefix), *parts, embed(suffix)), dim=1), {}

    return ClassicModel(model, tokenizer, encode, max_tokens=1024, causal=True)


def _quantize_seq2seq(model, load):
    import bitsandbytes as bnb
    from torch import nn

    quantization = load["quantization_config"]
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, nn.Linear) or name == "lm_head":
            continue
        path, _, child = name.rpartition(".")
        if quantization.load_in_8bit:
            quant = bnb.nn.Linear8bitLt(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                       has_fp16_weights=False)
            quant.weight = bnb.nn.Int8Params(layer.weight.detach(), requires_grad=False, has_fp16_weights=False)
        else:
            quant = bnb.nn.Linear4bit(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                      compute_dtype=load["torch_dtype"], compress_statistics=True, quant_type="nf4")
            quant.weight = bnb.nn.Params4bit(layer.weight.detach(), requires_grad=False, quant_type="nf4")
        if layer.bias is not None:
            quant.bias = layer.bias
        setattr(model.get_submodule(path), child, quant.to(load["device_map"][""]))
    model.is_loaded_in_8bit = quantization.load_in_8bit
    model.is_loaded_in_4bit = quantization.load_in_4bit


def _load_blap(root, load, config):
    import torch
    from torch.nn import functional as F
    from transformers import BertConfig, BertTokenizer, T5ForConditionalGeneration

    _ensure_transformers_prune_compat()
    source = config.trainer.vendor_repo or root / "blap-source"
    (module,) = _vendor_import(source, "blap.model.BLAP2.BLAP2_Pretrain")
    device, dtype = load["device_map"][""], load["torch_dtype"]
    spec = module.BLAP2_Stage2_Config.from_file(str(root / "config.json"))
    spec.LLM.t5_model = str(root / "flan-t5-xl")
    spec.atRandom = True

    class LocalStage(module.BLAP2_Stage2):
        @classmethod
        def init_tokenizer(cls, truncation_side="right"):
            tokenizer = BertTokenizer.from_pretrained(root / "bert-base-uncased", local_files_only=True,
                                                       truncation_side=truncation_side)
            tokenizer.add_special_tokens({"bos_token": "[DEC]"})
            return tokenizer

        @classmethod
        def initQformer(cls, num_query_token, audio_width, cross_attention_freq=2):
            bert = BertConfig.from_pretrained(root / "bert-base-uncased", local_files_only=True)
            bert.encoder_width = audio_width
            bert.add_cross_attention = True
            bert.cross_attention_freq = cross_attention_freq
            bert.query_length = num_query_token
            qformer = module.BertLMHeadModel(config=bert)
            return qformer, torch.nn.Parameter(torch.zeros(1, num_query_token, bert.hidden_size))

    # BLAP's copied T5 predates the move of generation to GenerationMixin.
    # Build the same decoder architecture with the current Transformers implementation.
    with _VENDOR_IMPORT_LOCK:
        original_t5 = module.T5ForConditionalGeneration
        module.T5ForConditionalGeneration = T5ForConditionalGeneration
        try:
            stage = LocalStage(spec, {}).eval()
        finally:
            module.T5ForConditionalGeneration = original_t5
    weights = torch.load(root / "checkpoint.ckpt", map_location="cpu", weights_only=False, mmap=True)
    stage.load_state_dict(weights["state_dict"])
    model = stage.t5_model.to(dtype=dtype)
    if "quantization_config" in load:
        _quantize_seq2seq(model, load)
    else:
        model.to(device)
    for item in (stage.audio_encoder, stage.ln_audio, stage.qformer, stage.t5_proj):
        item.to(device)
    query_tokens = stage.query_tokens.detach().to(device)
    tokenizer = stage.t5_tokenizer
    prompt = _tokens(tokenizer, spec.prompt, device)

    def encode(path, window):
        with torch.no_grad():
            parts = []
            for part in _chunks(window, 10):
                audio = _audio_tensor(path, part, 48000, device, length=480000)
                features = stage.ln_audio(F.avg_pool2d(stage.audio_encoder(audio)[2]["fine_grained_embedding"],
                                                       (32, 1)))
                query = stage.qformer.bert(
                    query_embeds=query_tokens,
                    encoder_hidden_states=features,
                    encoder_attention_mask=torch.ones(features.shape[:2], device=device, dtype=torch.long),
                    return_dict=True,
                )
                parts.append(stage.t5_proj(query.last_hidden_state).to(dtype))
            return torch.cat((*parts, model.get_input_embeddings()(prompt)), dim=1), {}

    return ClassicModel(model, tokenizer, encode, max_tokens=120)


def _load_lp_music_caps(root, load, config):
    import torch
    import torchaudio
    from safetensors.torch import load_file
    from torch import nn
    from torch.nn import functional as F
    from transformers import BartConfig, BartForConditionalGeneration, BartTokenizer

    device, dtype = load["device_map"][""], load["torch_dtype"]
    base = root / "bart-base"
    tokenizer = BartTokenizer.from_pretrained(base, local_files_only=True)
    model = BartForConditionalGeneration(BartConfig.from_pretrained(base, local_files_only=True))
    width = model.config.d_model
    encoder = nn.Module()
    encoder.mel_encoder = nn.Module()
    encoder.mel_encoder.spec_fn = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=160, power=None)
    encoder.mel_encoder.mel_scale = torchaudio.transforms.MelScale(128, 16000, 0, 8000, 513)
    encoder.conv1 = nn.Conv1d(128, width, 3, padding=1)
    encoder.conv_stack = nn.ModuleList(nn.Conv1d(width, width, 3, stride=2, padding=1) for _ in range(5))
    encoder.register_buffer("positional_embedding", torch.empty(32, width))
    if (root / "model.safetensors").is_file():
        weights = load_file(root / "model.safetensors")
    else:
        weights = torch.load(root / "transfer.pth", map_location="cpu", weights_only=True)
        weights = weights.get("model", weights.get("state_dict", weights))
    weights = {key.removeprefix("module."): value for key, value in weights.items()}
    encoder.load_state_dict({key.removeprefix("audio_encoder."): value for key, value in weights.items()
                             if key.startswith("audio_encoder.")})
    bart_weights = {key.removeprefix("bart."): value for key, value in weights.items() if key.startswith("bart.")}
    shared = ("model.shared.weight", "model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight",
              "lm_head.weight")
    embedding = next((bart_weights[key] for key in shared if key in bart_weights), None)
    if embedding is None:
        raise ConfigError("LP-MusicCaps checkpoint is missing the shared BART token embeddings.")
    for key in shared:
        bart_weights.setdefault(key, embedding)
    model.load_state_dict(bart_weights)
    encoder.to(device).eval()
    model.to(dtype=dtype)
    if "quantization_config" in load:
        _quantize_seq2seq(model, load)
    else:
        model.to(device)

    def encode(path, window):
        samples = _audio_tensor(path, window, 16000, device, length=160000)
        with torch.no_grad():
            spectrum = encoder.mel_encoder.spec_fn(samples).real.square()
            mel = 10 * encoder.mel_encoder.mel_scale(spectrum).clamp_min(1e-10).log10()
            hidden = F.gelu(encoder.conv1(mel))
            for layer in encoder.conv_stack:
                hidden = F.gelu(layer(hidden))
            return (hidden.transpose(1, 2) + encoder.positional_embedding).to(dtype), {}

    return ClassicModel(model, tokenizer, encode, max_tokens=128)


LOADERS = {"sonicverse": _load_sonicverse, "futga": _load_futga, "blap": _load_blap,
           "lp_music_caps": _load_lp_music_caps}
