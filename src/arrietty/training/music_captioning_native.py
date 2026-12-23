"""Local Transformers and PEFT routes for the released music captioning models."""
from __future__ import annotations

import functools
import json
import logging
import math
import re
from importlib import import_module
from math import gcd, log10, pi
from pathlib import Path

import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.configs.music_captioning import CLASSIC_CAPTIONERS, MAX_AUDIO_SECONDS, MODELS, SPECIALIZED_CAPTIONERS
from arrietty.music_captioning import audio_windows, decode_annotation
from arrietty.training.model_optimization import optimize_loaded_model

_LOGGER = logging.getLogger(__name__)
_AUTO_DEVICE_MAP_LALMS = frozenset({"qwen3_omni_30b", "audio_flamingo_3", "music_flamingo"})
SAFE_NATIVE_LORA_MAX_LR = 1e-3

ADAPTER_IDENTITY = "music-captioning-adapter.json"
SPECIALIZED_CLASSES = {"musilingo": "MusiLingoCaptioner", "songprep": "SongPrepCaptioner",
                       "songformer": "SongFormerCaptioner"}
ANNOTATION_PROMPT = (
    "Analyze this music and return JSON with caption, short_caption, genre, subgenre, mood, "
    "instruments, timbre, bpm, key, vocals, lyrics, sections, chords, beats and downbeats. "
    "Use seconds relative to the supplied audio. Include timestamps for chords, sections and lyrics "
    "when identifiable. Omit unknown fields. Preserve the original language of the lyrics."
)


def caption_load_precision(config):
    """Use load-time bnb quantization for large LALMs even when shared quantization_mode is set."""
    precision = config.music_captioning.precision
    shared_mode = getattr(config.trainer, "quantization_mode", "none")
    backend = getattr(config.trainer, "backend", "")
    device = str(getattr(config.trainer, "device", "cpu"))
    if shared_mode != "none":
        if backend in _AUTO_DEVICE_MAP_LALMS and device.startswith("cuda"):
            if shared_mode == "nf4":
                return "nf4_4bit"
            if shared_mode == "int8":
                return "int8"
        if precision in {"int8", "nf4_4bit"}:
            return "bf16"
    return precision


class _TrainerQuantProxy:
    def __init__(self, trainer):
        self._trainer = trainer

    def __getattr__(self, name):
        if name == "quantization_mode":
            return "none"
        return getattr(self._trainer, name)


class _ConfigQuantProxy:
    def __init__(self, config):
        self._config = config
        self.trainer = _TrainerQuantProxy(config.trainer)

    def __getattr__(self, name):
        return getattr(self._config, name)


def _build_load_device_map(backend: str, device: str, *, quantized: bool) -> dict[str, object]:
    import torch

    dev_str = str(device)
    if backend not in _AUTO_DEVICE_MAP_LALMS or not dev_str.startswith("cuda") or not torch.cuda.is_available():
        return {"device_map": {"": dev_str}}
    dev = torch.device(dev_str)
    dev_index = dev.index if dev.index is not None else torch.cuda.current_device()
    total_gib = torch.cuda.get_device_properties(dev_index).total_memory / (1024 ** 3)
    avail_gib = total_gib
    if hasattr(torch.cuda, "mem_get_info"):
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev_index)
            avail_gib = min(total_gib, free_bytes / (1024 ** 3))
        except Exception:
            avail_gib = total_gib
    needs_auto = (
        (backend == "qwen3_omni_30b" and avail_gib < 70.0)
        or (backend in {"audio_flamingo_3", "music_flamingo"} and (
            (quantized and avail_gib < 12.0) or (not quantized and avail_gib < 22.0)
        ))
    )
    if not needs_auto:
        return {"device_map": {"": dev_str}}
    gpu_gib = max(1, int(avail_gib - max(2.0, avail_gib * 0.12)))
    return {
        "device_map": "auto",
        "max_memory": {dev_index: f"{gpu_gib}GiB", "cpu": "64GiB"},
        "low_cpu_mem_usage": True,
    }


def optimize_native_captioner(config, captioner, *, training):
    from contextlib import nullcontext

    import torch

    if not hasattr(captioner, "model"):
        from arrietty.block_swap_config import block_swap_requested

        if (getattr(config.trainer, "quantization_mode", "none") != "none" or block_swap_requested(config)
                or (training and getattr(config.trainer, "gradient_checkpointing", False))):
            raise ConfigError("Captioner does not expose a model for the requested optimization.")
        return nullcontext()
    if not training and getattr(config.trainer, "quantization_mode", "none") != "none":
        captioner.model.requires_grad_(False)
    mode = "train" if training and config.trainer.backend != "songformer" else "infer"
    opt_config = (
        _ConfigQuantProxy(config)
        if getattr(captioner, "_load_quantized", False)
        and getattr(config.trainer, "quantization_mode", "none") != "none"
        else config
    )
    return optimize_loaded_model(
        captioner.model, opt_config, device=torch.device(config.trainer.device), mode=mode,
    )


def _prompt(variant):
    if variant == "tempo_rl_singletask_music":
        return "[audio:music] Describe the music with timestamped instrument, tempo, chord and statistics spans."
    if variant in MODELS["music_flamingo"]:
        return ANNOTATION_PROMPT.replace("sections, chords", "sections, harmony, chords")
    if variant == "acestep_transcriber":
        return "*Task* Transcribe this audio in detail"
    if variant == "acestep_captioner_11b":
        return "*Task* Describe this audio in detail\n" + ANNOTATION_PROMPT
    if variant == "mufun_acestep":
        return 'Return the musical tags and lyrics as a JSON object with "prompt" and "lyrics" fields.'
    return ANNOTATION_PROMPT


def _waveform(path, window, rate):
    from scipy.signal import resample_poly

    samples, source_rate = sf.read(path, start=window.start, stop=window.end, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if source_rate == rate:
        return mono
    divisor = gcd(source_rate, rate)
    return resample_poly(mono, rate // divisor, source_rate // divisor)


def _flamingo_checkpoint(checkpoint, variant, *, allow_cache):
    def complete(path):
        if not (path / "config.json").is_file():
            return False
        if (path / "model.safetensors").is_file():
            return True
        try:
            index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
            shards = set(index["weight_map"].values())
            return bool(shards) and all((path / shard).is_file() for shard in shards)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    if complete(checkpoint):
        return checkpoint
    repo = MODELS["music_flamingo"][variant]
    if allow_cache:
        try:
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
        except ImportError:
            pass
        else:
            try:
                cached = Path(snapshot_download(repo, local_files_only=True))
                if complete(cached):
                    return cached
            except LocalEntryNotFoundError:
                pass
    raise ConfigError(f"Music Flamingo is gated. Accept the terms at https://huggingface.co/{repo} and use an "
                      f"authorized HF token (HF_TOKEN) to provision a complete local snapshot at {checkpoint} "
                      "or in the Hugging Face cache before native execution.")


def native_checkpoint(config):
    settings = config.music_captioning
    backend, variant = config.trainer.backend, config.trainer.model_variant
    if backend in SPECIALIZED_CAPTIONERS:
        module = import_module(f"arrietty.training.music_captioning_{backend}")
        return getattr(module, f"{backend}_checkpoint")(config)
    if backend in CLASSIC_CAPTIONERS:
        from arrietty.training.music_captioning_classic import classic_checkpoint

        return classic_checkpoint(config)
    checkpoint = settings.native_checkpoint or config.trainer.checkpoints_dir / variant
    if backend == "music_flamingo":
        return _flamingo_checkpoint(checkpoint, variant, allow_cache=settings.native_checkpoint is None)
    if not (checkpoint / "config.json").is_file():
        raise ConfigError(f"Expected a provisioned {variant} checkpoint directory at {checkpoint}.")
    if backend == "tempo_rl_music" and not (checkpoint / "time_proj.pt").is_file():
        raise ConfigError(f"TEMPO requires time_proj.pt alongside the model weights at {checkpoint}.")
    return checkpoint


def _install_tempo_projector(model, path):
    import torch

    # TEMPO saves just the time projection; retain the AF3 projector and its loaded weights.
    projector = getattr(model, "multi_modal_projector", None)
    if projector is None:
        projector = model.model.multi_modal_projector
    reference = projector.linear_1.weight
    try:
        weight = torch.load(path, map_location="cpu", weights_only=True)["weight"]
        if (not isinstance(weight, torch.Tensor) or weight.shape != (projector.linear_1.in_features, 64)
                or not torch.is_floating_point(weight) or not torch.isfinite(weight).all()):
            raise ValueError("invalid temporal projection weight")
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Cannot load TEMPO temporal projection at {path}: {exc}") from exc
    projector.register_buffer("time_projection", weight.to(reference), persistent=False)

    def add_time(module, args):
        (features,) = args
        times = torch.arange(features.shape[-2], device=features.device, dtype=torch.float32) * 0.04
        freqs = torch.logspace(log10(1 / 60), log10(1 / 0.08), 32, device=features.device,
                               dtype=torch.float32)
        phase = 2 * pi * times[:, None] * freqs
        encoding = torch.cat((phase.sin(), phase.cos()), dim=-1).to(module.time_projection)
        signal = torch.nn.functional.linear(encoding, module.time_projection)
        return (features.to(signal.dtype) + signal,)

    projector.register_forward_pre_hook(add_time)


class NativeCaptioner:
    def __init__(self, config, *, training=False):
        backend = self.backend = config.trainer.backend
        variant = self.variant = config.trainer.model_variant
        self.question = (getattr(config.music_captioning, "question", "") or "").strip()
        checkpoint = native_checkpoint(config)
        precision = caption_load_precision(config)
        quantized = precision in {"int8", "nf4_4bit"}
        self._load_quantized = quantized
        device = config.trainer.device
        if quantized and not str(device).startswith("cuda"):
            raise ConfigError("Native int8 and NF4 captioning require a CUDA device.")

        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        device_kwargs = _build_load_device_map(backend, device, quantized=quantized)
        load = {"torch_dtype": dtype, "local_files_only": True, **device_kwargs}
        if quantized:
            # Keep the audio frontend floating point.
            skip = {"acestep_captioner": ["audio_tower", "visual", "lm_head"],
                    "qwen3_omni_30b": ["audio_tower", "visual", "lm_head"],
                    "moss_music": ["audio_encoder", "audio_adapter", "deepstack_audio_merger_list", "lm_head"],
                    "mufun": ["vision_tower", "connector", "lm_head"],
                    "music_flamingo": ["audio_tower", "multi_modal_projector", "lm_head"],
                    "audio_flamingo_3": ["audio_tower", "multi_modal_projector", "lm_head"],
                    "tempo_rl_music": ["audio_tower", "multi_modal_projector", "lm_head"],
                    "laion_music_whisper": ["encoder", "proj_out"]}[backend]
            bnb_kwargs = {
                "load_in_8bit": precision == "int8",
                "load_in_4bit": precision == "nf4_4bit",
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": dtype,
                "llm_int8_skip_modules": skip,
            }
            if device_kwargs.get("device_map") == "auto":
                bnb_kwargs["llm_int8_enable_fp32_cpu_offload"] = True
            load["quantization_config"] = BitsAndBytesConfig(**bnb_kwargs)
        if backend == "acestep_captioner":
            from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

            self.processor = Qwen2_5OmniProcessor.from_pretrained(checkpoint, local_files_only=True)
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(checkpoint, **load)
            self.tokenizer = self.processor.tokenizer
        elif backend == "qwen3_omni_30b":
            try:
                from transformers import Qwen3OmniMoeProcessor as _Q3Proc
                from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as _Q3Model
                _stock_q3 = True
            except ImportError:
                _Q3Proc = AutoProcessor
                _Q3Model = AutoModelForCausalLM
                _stock_q3 = False

            _q3_kwargs = {"local_files_only": True} if _stock_q3 else {"trust_remote_code": True, "local_files_only": True}
            _q3_load = dict(load) if _stock_q3 else {"trust_remote_code": True, **load}
            self.processor = _Q3Proc.from_pretrained(checkpoint, **_q3_kwargs)
            model = _Q3Model.from_pretrained(checkpoint, **_q3_load)
            self.tokenizer = getattr(self.processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
                checkpoint, **_q3_kwargs,
            )
        elif backend == "moss_music":
            from transformers import AutoConfig, PretrainedConfig
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            moss_config = AutoConfig.from_pretrained(
                checkpoint, trust_remote_code=True, local_files_only=True,
            )
            for sub_attr in ("audio_config", "text_config", "language_config"):
                sub_val = getattr(moss_config, sub_attr, None)
                if isinstance(sub_val, dict):
                    setattr(moss_config, sub_attr, PretrainedConfig(**sub_val))
            model_class = get_class_from_dynamic_module(
                "modeling_moss_music.MossMusicModel", str(checkpoint), local_files_only=True,
            )
            model = model_class.from_pretrained(checkpoint, config=moss_config, **load)
            for _layer in getattr(getattr(model, "audio_encoder", None), "layers", ()):
                _orig_layer_fwd = _layer.forward

                @functools.wraps(_orig_layer_fwd)
                def _moss_whisper_layer_fwd(*args, _orig=_orig_layer_fwd, **kwargs):
                    out = _orig(*args, **kwargs)
                    return out if isinstance(out, tuple) else (out,)

                _layer.forward = _moss_whisper_layer_fwd
            _orig_moss_fwd = model.forward

            @functools.wraps(_orig_moss_fwd)
            def _moss_compat_fwd(*args, _orig=_orig_moss_fwd, **kwargs):
                mask = kwargs.get("audio_input_mask")
                ids = kwargs.get("input_ids")
                embeds = kwargs.get("inputs_embeds")
                seq_len = (
                    ids.shape[1] if ids is not None else (embeds.shape[1] if embeds is not None else None)
                )
                if mask is not None and seq_len is not None and mask.shape[1] < seq_len:
                    pad = torch.zeros(
                        (mask.shape[0], seq_len - mask.shape[1]), dtype=mask.dtype, device=mask.device
                    )
                    kwargs["audio_input_mask"] = torch.cat((mask, pad), dim=1)
                elif kwargs.get("audio_data") is not None and mask is None:
                    kwargs["audio_data"] = None
                    kwargs["audio_data_seqlens"] = None
                return _orig(*args, **kwargs)

            model.forward = _moss_compat_fwd
            self.processor = AutoProcessor.from_pretrained(
                checkpoint, trust_remote_code=True, local_files_only=True, enable_time_marker=True,
            )
            self.tokenizer = self.processor.tokenizer
        elif backend == "mufun":
            import os
            import torch
            from huggingface_hub.constants import HF_HUB_OFFLINE
            from transformers import PreTrainedModel

            if not HF_HUB_OFFLINE and os.environ.get("HF_HUB_OFFLINE") != "1":
                raise ConfigError("Set HF_HUB_OFFLINE=1 before launching MuFun. Its upstream loader also "
                                  "requires openai/whisper-large-v3 in the local Hugging Face cache.")
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
            # Transformers 5 initializes outer from_pretrained under a meta device context
            # and passes recompute_mapping= to tie_weights(); MuFun's custom TinyLlava class
            # performs nested from_pretrained calls (Whisper/Qwen) and uses v4 tie_weights(self).
            import inspect as _inspect

            _orig_fp = PreTrainedModel.from_pretrained.__func__
            _depth = [0]

            def _nested_cpu_fp(cls, *a, **kw):
                _orig_tw = getattr(cls, "tie_weights", None)
                if callable(_orig_tw) and not getattr(_orig_tw, "_arrietty_tw_compat", False):
                    try:
                        _sig = _inspect.signature(_orig_tw)
                        _has_var = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values())
                        if not _has_var and "recompute_mapping" not in _sig.parameters:
                            _allowed = set(_sig.parameters)

                            def _compat_tw(self, *ta, _fn=_orig_tw, _ok=_allowed, **tkw):
                                return _fn(self, *ta, **{k: v for k, v in tkw.items() if k in _ok})

                            _compat_tw._arrietty_tw_compat = True
                            cls.tie_weights = _compat_tw
                    except (TypeError, ValueError):
                        pass
                _depth[0] += 1
                try:
                    if _depth[0] > 1:
                        with torch.device("cpu"):
                            return _orig_fp(cls, *a, **kw)
                    return _orig_fp(cls, *a, **kw)
                finally:
                    _depth[0] -= 1

            PreTrainedModel.from_pretrained = classmethod(_nested_cpu_fp)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    checkpoint, trust_remote_code=True, low_cpu_mem_usage=False, **load,
                )
            finally:
                PreTrainedModel.from_pretrained = classmethod(_orig_fp)
            for _sub in ("vision_tower", "connector"):
                _mod = getattr(model, _sub, None)
                if _mod is not None:
                    _mod.to(device=device, dtype=dtype)
        else:
            if backend == "laion_music_whisper":
                from transformers import WhisperForConditionalGeneration as model_class
            elif backend == "music_flamingo":
                from transformers import MusicFlamingoForConditionalGeneration as model_class
            else:
                from transformers import AudioFlamingo3ForConditionalGeneration as model_class

            self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            if backend != "laion_music_whisper":
                self.processor.max_audio_len = MAX_AUDIO_SECONDS[backend]
            self.tokenizer = self.processor.tokenizer
            model = model_class.from_pretrained(checkpoint, **load)
            if backend == "laion_music_whisper":
                model.config.forced_decoder_ids = None
                model.generation_config.forced_decoder_ids = None
            elif backend == "tempo_rl_music":
                _install_tempo_projector(model, checkpoint / "time_proj.pt")
        self.base = self.model = model
        self.device = model.get_input_embeddings().weight.device
        self.max_tokens = {
            "laion_music_whisper": 440,
            "moss_music": 256,
            "mufun": 256,
            "music_flamingo": 2048,
            "audio_flamingo_3": 2048,
            "qwen3_omni_30b": 2048,
        }.get(backend, 4096)
        if training:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if backend in {"acestep_captioner", "qwen3_omni_30b"}:
                targets = r"model\.(?:language_model\.)?layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
            elif backend == "laion_music_whisper":
                targets = r"model\.decoder\.layers\.\d+\.(?:self_attn|encoder_attn)\.(?:q_proj|k_proj|v_proj|out_proj)"
            elif backend in {"music_flamingo", "audio_flamingo_3", "tempo_rl_music"}:
                targets = r"(?:model\.)?language_model\..*\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
            else:
                targets = r"language_model\..*\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
            if quantized:
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
            self.model = get_peft_model(model, LoraConfig(
                r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                target_modules=targets, bias="none",
            ))
            self.model.train()
        elif config.eval.adapter_path is not None:
            from peft import PeftModel

            adapter = config.eval.adapter_path
            if adapter.is_file():
                adapter = adapter.parent
            try:
                identity = json.loads((adapter / ADAPTER_IDENTITY).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigError(f"Cannot read native caption adapter metadata at {adapter}.") from exc
            if identity != {"backend": backend, "variant": variant}:
                raise ConfigError("Native music captioning adapter model mismatch.")
            adapter_device_map = "auto" if device_kwargs.get("device_map") == "auto" else {"": str(device)}
            self.model = PeftModel.from_pretrained(model, adapter, local_files_only=True, device_map=adapter_device_map)
        if not training:
            self.model.eval()
        self.dtype = model.get_input_embeddings().weight.dtype

    def _segments(self, path, window):
        return None if window.start == 0 and window.end == sf.info(path).frames else list(window.times.values())

    def _effective_prompt(self) -> str:
        question = (getattr(self, "question", "") or "").strip()
        return question or _prompt(self.variant)

    def _inputs(self, path, window):
        import torch

        prompt = self._effective_prompt()
        if self.backend == "mufun":
            upstream = import_module(type(self.base).__module__)
            text = upstream.TextPreprocess(self.tokenizer, "qwen2_instruct")
            audio = upstream.AudioPreprocess(self.base.vision_tower._image_processor, self.base.config)
            message = upstream.Message()
            message.add_message("<audio>\n" + prompt)
            ids = text(message.messages, mode="eval")["input_ids"].unsqueeze(0)
            features, size = upstream.load_audios(audio, str(path), self._segments(path, window))
            images = torch.cat(features, dim=0)
            if torch.is_floating_point(images):
                images = images.to(dtype=self.dtype)
            return {"input_ids": ids.to(self.device), "images": images.to(self.device),
                    "image_sizes": [size]}
        if self.backend == "moss_music":
            samples = _waveform(path, window, self.processor.config.mel_sr)
            inputs = self.processor(text=prompt, audios=[samples], return_tensors="pt")
            inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id
        elif self.backend == "laion_music_whisper":
            rate = self.processor.feature_extractor.sampling_rate
            inputs = self.processor(_waveform(path, window, rate), sampling_rate=rate, return_tensors="pt")
        else:
            extractor = self.processor.feature_extractor
            samples = _waveform(path, window, extractor.sampling_rate)
            if self.backend == "qwen3_omni_30b":
                question = (getattr(self, "question", "") or "").strip()
                content = [{"type": "audio"}]
                if question:
                    content.append({"type": "text", "text": question})
                message = [{"role": "user", "content": content}]
            else:
                message = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "audio"}]}]
            text = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            extra = {}
            if self.backend in {"acestep_captioner", "qwen3_omni_30b"} and hasattr(extractor, "n_samples"):
                extra["audio_kwargs"] = {"max_length": max(extractor.n_samples, samples.size)}
            inputs = self.processor(text=text, audio=[samples], return_tensors="pt", **extra)
        return {key: value.to(device=self.device, dtype=self.dtype) if torch.is_floating_point(value)
                else value.to(self.device) for key, value in inputs.items()}

    def annotate(self, path, window):
        import torch

        with torch.inference_mode():
            if self.backend == "mufun":
                return self.model.chat(
                    self.tokenizer, "<audio>\n" + self._effective_prompt(), str(path),
                    segs=self._segments(path, window), temperature=0, max_new_tokens=self.max_tokens,
                )
            inputs = self._inputs(path, window)
            if self.backend == "laion_music_whisper":
                if self.variant == "laion_music_whisper":
                    encoder = self.base.get_encoder()(**inputs, return_dict=True)
                    inputs = {k: v for k, v in inputs.items() if k != "input_features"}
                    inputs["encoder_outputs"] = encoder
                ids = self.model.generate(**inputs, max_new_tokens=self.max_tokens, num_beams=1, do_sample=False)
                answer = self.tokenizer.decode(ids[0], skip_special_tokens=True)
                if self.variant == "vocal_music_whisper":
                    return answer
                fingerprint = encoder.last_hidden_state[0].float().mean(dim=0).tolist()
                return {"raw_text": answer, **decode_annotation(answer, self.variant), "fingerprint": fingerprint}
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=4,
            )
            ids = generated[0] if isinstance(generated, tuple) else generated
            ids = ids[0, inputs["input_ids"].shape[1]:]
            if self.backend == "tempo_rl_music":
                specials = set(self.tokenizer.all_special_ids) - {
                    idx for token, idx in self.tokenizer.get_added_vocab().items()
                    if re.fullmatch(r"<\|\d{1,2}\.\d\|>", token)
                }
                return self.tokenizer.decode([idx for idx in ids.tolist() if idx not in specials],
                                             skip_special_tokens=False)
            return self.tokenizer.decode(ids, skip_special_tokens=True)

    def loss(self, path, window, target):
        import torch

        if self.variant == "acestep_transcriber":
            answer = "# Lyrics\n" + target["lyrics"]
        elif self.variant == "mufun_acestep":
            answer = json.dumps({"prompt": target.get("caption", ""), "lyrics": target.get("lyrics", "")},
                                ensure_ascii=False)
        elif self.backend in {"tempo_rl_music", "laion_music_whisper"}:
            answer = target.get("caption") or target["lyrics"]
        else:
            answer = json.dumps(target, ensure_ascii=False)
        inputs = self._inputs(path, window)
        if self.backend == "laion_music_whisper":
            tokens = self.tokenizer.encode(answer, truncation=True, max_length=self.base.config.max_target_positions)
            if tokens[0] == self.base.config.decoder_start_token_id:
                tokens = tokens[1:]
            return self.model(**inputs, labels=inputs["input_features"].new_tensor(tokens, dtype=torch.long)[None],
                              use_cache=False).loss
        ids = inputs["input_ids"]
        expected = self.tokenizer.encode(answer, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        tokens = ids.new_tensor([expected])
        inputs["input_ids"] = torch.cat((ids, tokens), dim=1)
        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(ids)
        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(tokens)), dim=1)
        if "audio_input_mask" in inputs:
            inputs["audio_input_mask"] = torch.cat(
                (inputs["audio_input_mask"], torch.zeros_like(tokens, dtype=torch.bool)), dim=1,
            )
        labels = torch.cat((torch.full_like(ids, -100), tokens), dim=1)
        return self.model(**inputs, labels=labels, use_cache=False).loss


def create_native_captioner(config, *, training=False):
    backend = config.trainer.backend
    if backend in SPECIALIZED_CAPTIONERS:
        module = import_module(f"arrietty.training.music_captioning_{backend}")
        return getattr(module, SPECIALIZED_CLASSES[backend])(config, training=training)
    if backend in CLASSIC_CAPTIONERS:
        from arrietty.training.music_captioning_classic import ClassicCaptioner

        return ClassicCaptioner(config, training=training)
    if training:
        return NativeCaptioner(config, training=True)
    return NativeCaptioner(config)


def train_native(config, examples, destination, update_metrics):
    captioner = create_native_captioner(config, training=True)
    with optimize_native_captioner(config, captioner, training=True):
        _train_loaded_captioner(config, examples, destination, update_metrics, captioner)


def _build_captioner_optimizer(config, model):
    trainer = config.trainer
    import torch

    raw_lr = float(getattr(trainer, "learning_rate", 2e-4))
    lr = min(raw_lr, SAFE_NATIVE_LORA_MAX_LR)
    if raw_lr > SAFE_NATIVE_LORA_MAX_LR:
        _LOGGER.warning(
            "Clamping native captioner LoRA learning_rate from %s to %s for training stability.",
            raw_lr, lr,
        )
    weight_decay = float(getattr(trainer, "weight_decay", 0.0))
    opt_type = str(getattr(trainer, "optimizer_type", "adamw") or "adamw").strip().lower()
    from arrietty.training.lora_utils import build_sota_optimizer

    lora = getattr(config, "lora", None)
    loraplus_lr_ratio = float(getattr(lora, "loraplus_lr_ratio", 1.0))
    loraplus_scope = str(getattr(lora, "loraplus_scope", "lora_ab"))
    loraplus_lr_embedding = getattr(lora, "loraplus_lr_embedding", 0.0) or None
    loraplus_fail_if_unsupported = bool(getattr(lora, "loraplus_fail_if_unsupported", True))
    if opt_type not in {"sgd", "paged_adamw_8bit"}:
        return build_sota_optimizer(
            model, opt_type, lr=lr, weight_decay=weight_decay, loraplus_lr_ratio=loraplus_lr_ratio,
            loraplus_scope=loraplus_scope, loraplus_lr_embedding=loraplus_lr_embedding,
            loraplus_fail_if_unsupported=loraplus_fail_if_unsupported,
        )
    from arrietty.training.peft_native import optimizer_groups

    params = optimizer_groups(model, lr, loraplus_lr_ratio, scope=loraplus_scope,
                              lr_embedding=loraplus_lr_embedding,
                              fail_if_unsupported=loraplus_fail_if_unsupported)
    if opt_type == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
    if opt_type == "paged_adamw_8bit":
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ConfigError(f"trainer.optimizer_type={opt_type} requires bitsandbytes.") from exc
        cls = bnb.optim.PagedAdamW8bit
        return cls(params, lr=lr, weight_decay=weight_decay)
    raise ConfigError(f"Unsupported native music captioning optimizer_type: {opt_type}")


def _build_captioner_scheduler(optimizer, trainer, total_steps: int):
    import torch

    sched_type = str(getattr(trainer, "scheduler_type", "constant") or "constant").strip().lower()
    warmup = max(0, min(int(getattr(trainer, "warmup_steps", 0) or 0), total_steps))

    def _lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(max(1, warmup))
        if sched_type in {"constant", "constant_with_warmup"}:
            return 1.0
        progress = float(current_step - warmup) / float(max(1, total_steps - warmup))
        progress = min(1.0, max(0.0, progress))
        if sched_type == "linear":
            return max(0.0, 1.0 - progress)
        if sched_type == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        if sched_type == "cosine_restarts":
            cycle = (progress * 2.0) % 1.0
            return 0.5 * (1.0 + math.cos(math.pi * cycle))
        raise ConfigError(f"Unsupported native music captioning scheduler_type: {sched_type}")

    if sched_type not in {"constant", "constant_with_warmup", "linear", "cosine", "cosine_restarts"}:
        raise ConfigError(f"Unsupported native music captioning scheduler_type: {sched_type}")
    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _save_captioner_checkpoint(captioner, destination: Path) -> None:
    from arrietty.training.runtime_io import write_json_atomic

    destination.mkdir(parents=True, exist_ok=True)
    if hasattr(captioner, "save_adapter"):
        captioner.save_adapter(destination)
    else:
        captioner.model.save_pretrained(destination, safe_serialization=True)
    write_json_atomic(destination / ADAPTER_IDENTITY, {"backend": captioner.backend, "variant": captioner.variant})


def _train_loaded_captioner(config, examples, destination, update_metrics, captioner):
    import torch

    trainer = config.trainer
    params = [parameter for parameter in captioner.model.parameters() if parameter.requires_grad]
    optimizer = _build_captioner_optimizer(config, captioner.model)
    batches = [(path, window, target) for path, target in examples
               for window in audio_windows(path, config.music_captioning, config.trainer.backend)]
    accumulation = max(1, trainer.batch_size * trainer.gradient_accumulation)
    steps_per_epoch = max(1, math.ceil(len(batches) / accumulation)) if batches else 0
    total_steps = max(1, trainer.epochs * max(1, steps_per_epoch))
    scheduler = _build_captioner_scheduler(optimizer, trainer, total_steps)
    save_every = int(getattr(trainer, "save_every", 0) or 0)
    step = 0
    for epoch in range(1, trainer.epochs + 1):
        for start in range(0, len(batches), accumulation):
            batch = batches[start:start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for path, window, target in batch:
                loss = captioner.loss(path, window, target)
                if not torch.isfinite(loss):
                    raise ConfigError("Music captioning training produced a non-finite loss.")
                (loss / len(batch)).backward()
                total += float(loss.detach())
            if trainer.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, trainer.max_grad_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            update_metrics(epoch, trainer.epochs, {
                "global_step": step,
                "epoch": epoch,
                "loss": total / len(batch),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            })
        if save_every > 0 and epoch < trainer.epochs and epoch % save_every == 0:
            _save_captioner_checkpoint(captioner, destination.parent / f"checkpoint-epoch-{epoch}")
    _save_captioner_checkpoint(captioner, destination)
