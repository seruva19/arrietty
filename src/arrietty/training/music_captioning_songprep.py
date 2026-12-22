"""Local SongPrep codec and language-model inference and adapter training.

The protocol is documented by https://github.com/tencent-ailab/SongPrep/blob/main/run.py
and its tokenizer and ``mucodec/generate_1rvq.py``. The codec implementation is
provided separately by the user; SongPrep's license restricts its use to research.
"""
from __future__ import annotations

import json
import re
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from arrietty.config_base import ConfigError

_LABELS = ("[verse]", "[chorus]", "[bridge]", "[intro]", "[outro]", "[inst]", "[silence]", "[blank]")
_CODEBOOK_SIZE = 16384
_MAX_TOKENS = 8192
_RATE = 48000
_SEGMENT = re.compile(r"\[([^\[\]]+)\]\s*\[\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*\]")


def songprep_checkpoint(config):
    root = Path(config.music_captioning.native_checkpoint or
                config.trainer.checkpoints_dir / config.trainer.model_variant)
    names = ("config.json", "mucodec.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json")
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise ConfigError(f"Expected local SongPrep assets at {root}: {', '.join(missing)}.")
    if not (root / "model.safetensors").is_file():
        try:
            index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
            shards = set(index["weight_map"].values())
            if not shards or any(not isinstance(name, str) or Path(name).name != name
                                 or not (root / name).is_file() for name in shards):
                raise ValueError("missing or invalid shard")
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            raise ConfigError(f"Expected complete local SongPrep model safetensors at {root}.") from exc
    return root


def _load_tokenizer(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, padding_side="right", use_fast=False, trust_remote_code=True, local_files_only=True,
    )
    tokenizer.add_tokens(list(_LABELS))
    tokenizer.add_special_tokens({"pad_token": "<|extra_0|>"})
    tokenizer.add_special_tokens({"sep_token": "<|extra_1|>"})
    return tokenizer


def _load_codec(root, device):
    import inspect
    from arrietty.transformers_compat import install_wav2vec2_conformer_compat

    install_wav2vec2_conformer_compat()
    try:
        from mucodec.generate_1rvq import Tango
    except ImportError as exc:
        raise ConfigError(f"SongPrep requires the upstream mucodec package and its dependencies on PYTHONPATH: {exc}") from exc
    source = Path(inspect.getfile(Tango)).parent
    codec_config = source / "our_MERT_BESTRQ/mert_fairseq/models/musicfm/model/w2v2_config.json"
    if not codec_config.is_file():
        raise ConfigError(f"SongPrep requires its upstream local codec configuration at {codec_config}.")
    return Tango(model_path=str(root / "mucodec.safetensors"), device=device)


def _load_model(root, options):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(root, **options)


def _parse_output(raw, duration):
    """Keep timestamps relative to the input window, and retain the original output."""
    matches = list(_SEGMENT.finditer(raw))
    sections, lyrics = [], []
    for index, match in enumerate(matches):
        start, end = float(match[2]), float(match[3])
        if not 0 <= start < end or start >= duration:
            continue
        end = min(end, duration)
        if end <= start:
            continue
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        text = raw[match.end():stop].strip(" ;\t\r\n")
        sections.append({"label": match[1].strip(), "start_sec": start, "end_sec": end})
        if text:
            lyrics.append({"text": text, "start_sec": start, "end_sec": end})
    result = {"raw_text": raw, "sections": sections, "timestamped_lyrics": lyrics}
    if not matches and raw.strip():
        result["lyrics"] = raw.strip()
    return result


def _timed_rows(structure):
    """Collect sections and lyrics with their enclosing window's song-time offset."""
    records = structure if isinstance(structure, list) else [structure]
    sections, lyrics = [], []
    for record in records:
        if not isinstance(record, dict):
            raise ConfigError("SongPrep structure must contain section mappings.")
        if "sections" in record or "timestamped_lyrics" in record:
            offset = record.get("start_sec", 0)
            sections.extend((offset, section) for section in record.get("sections", []))
            lyrics.extend((offset, lyric) for lyric in record.get("timestamped_lyrics", []))
        elif "label" in record:
            sections.append((0, record))
    return sections, lyrics


def _format_target(target, window):
    """Serialize aligned sections in SongPrep's window-relative output format."""
    structure = target.get("structure")
    if not structure:
        text = target.get("lyrics", "")
        if not isinstance(text, str) or not text.strip():
            raise ConfigError("SongPrep training requires lyrics or timed structure with sections.")
        return text.strip()
    window_start, window_end = window.start / window.rate, window.end / window.rate
    segments = []
    rows, timed_lyrics = _timed_rows(structure)
    has_lyrics = False
    for offset, row in rows:
        try:
            label = str(row["label"]).strip()
            start, end = float(offset) + float(row["start_sec"]), float(offset) + float(row["end_sec"])
            if not label or any(char in label for char in "[];") or not all(map(isfinite, (start, end))) or start >= end:
                raise ValueError("invalid section")
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError("SongPrep sections require a label and valid start_sec/end_sec.") from exc
        if end <= window_start or start >= window_end:
            continue
        text = row.get("lyrics", row.get("lyric", row.get("text", "")))
        # A section's untimed lyric cannot be split reliably across training windows.
        text = str(text).strip() if start >= window_start and end <= window_end and text else ""
        if not text:
            aligned = []
            for lyric_offset, lyric in timed_lyrics:
                try:
                    lyric_start = float(lyric_offset) + float(lyric["start_sec"])
                    lyric_end = float(lyric_offset) + float(lyric["end_sec"])
                    lyric_text = lyric.get("text", lyric.get("lyrics", ""))
                except (KeyError, TypeError, ValueError, AttributeError) as exc:
                    raise ConfigError("SongPrep timestamped lyrics require start_sec, end_sec and text.") from exc
                if (start <= lyric_start < lyric_end <= end and window_start <= lyric_start
                        and lyric_end <= window_end and lyric_text):
                    aligned.append(str(lyric_text).strip())
            text = " ".join(aligned)
        has_lyrics |= bool(text)
        left, right = max(start, window_start) - window_start, min(end, window_end) - window_start
        segments.append(f"[{label}][{left:.2f}:{right:.2f}]{text}")
    if (target.get("lyrics") or timed_lyrics) and not has_lyrics:
        raise ConfigError("SongPrep requires timed lyrics aligned to sections when a structure target is supplied.")
    if segments:
        return " ; ".join(segments)
    raise ConfigError("SongPrep training structure has no sections overlapping the audio window.")


class SongPrepCaptioner:
    def __init__(self, config, *, training=False):
        from arrietty.training.music_captioning_native import caption_load_precision

        self.backend = config.trainer.backend
        self.variant = config.trainer.model_variant
        root = songprep_checkpoint(config)
        device = str(config.trainer.device)
        precision = caption_load_precision(config)
        quantized = precision in {"int8", "nf4_4bit"}
        if quantized and not device.startswith("cuda"):
            raise ConfigError("Native int8 and NF4 captioning require a CUDA device.")
        adapter = None
        if not training and config.eval.adapter_path is not None:
            from arrietty.training.music_captioning_native import ADAPTER_IDENTITY

            adapter = Path(config.eval.adapter_path)
            if adapter.is_file():
                adapter = adapter.parent
            try:
                identity = json.loads((adapter / ADAPTER_IDENTITY).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigError(f"Cannot read native caption adapter metadata at {adapter}.") from exc
            if identity != {"backend": self.backend, "variant": self.variant}:
                raise ConfigError("Native music captioning adapter model mismatch.")
        import torch

        dtype = torch.float32 if device == "cpu" else torch.float16 if precision == "fp16" else torch.bfloat16
        options = {"torch_dtype": dtype, "device_map": {"": device}, "local_files_only": True,
                   "trust_remote_code": True}
        if quantized:
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=precision == "int8", load_in_4bit=precision == "nf4_4bit",
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
            )
        self.tokenizer = _load_tokenizer(root)
        self.text_offset = len(self.tokenizer.get_vocab())
        self.codec = _load_codec(root, device)
        model = _load_model(root, options)
        if model.get_input_embeddings().weight.shape[0] < self.text_offset + _CODEBOOK_SIZE:
            raise ConfigError("SongPrep checkpoint does not contain its complete audio-token vocabulary.")
        self.device = model.get_input_embeddings().weight.device
        if training:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if quantized:
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
            model = get_peft_model(model, LoraConfig(
                r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none",
            ))
        elif adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter, local_files_only=True, device_map={"": device})
        self.model = model
        self.model.train(training)

    def _audio_prompt(self, path, window):
        import torch

        samples, rate = sf.read(path, start=window.start, stop=window.end, dtype="float32", always_2d=True)
        if not len(samples) or samples.shape[1] not in (1, 2) or not np.isfinite(samples).all():
            raise ConfigError("SongPrep requires non-empty finite mono or stereo audio.")
        if rate != window.rate:
            raise ConfigError("SongPrep audio window rate does not match the source file.")
        if int(len(samples) / rate * 25) + 3 >= _MAX_TOKENS:
            raise ConfigError("SongPrep audio exceeds the 8192-token context; use a shorter recording.")
        wave = torch.from_numpy(np.ascontiguousarray(samples.T))
        if rate != _RATE:
            import torchaudio

            wave = torchaudio.functional.resample(wave, rate, _RATE)
        with torch.no_grad():
            codes = self.codec.sound2code(wave)[0][0].to(device=self.device, dtype=torch.long)
        if codes.ndim != 1 or not codes.numel() or codes.min().item() < 0 or codes.max().item() >= _CODEBOOK_SIZE:
            raise ConfigError("SongPrep codec returned invalid audio-token IDs.")
        sep = torch.tensor([self.tokenizer.sep_token_id], dtype=torch.long, device=self.device)
        prompt = torch.cat((sep, codes + self.text_offset, sep)).unsqueeze(0)
        if prompt.shape[1] >= _MAX_TOKENS:
            raise ConfigError("SongPrep audio exceeds the 8192-token context; use a shorter recording.")
        return prompt

    def annotate(self, path, window):
        import torch

        stops = list(dict.fromkeys((self.tokenizer.eos_token_id, self.tokenizer.sep_token_id)))
        with torch.inference_mode():
            prompt = self._audio_prompt(path, window)
            output = self.model.generate(
                input_ids=prompt, max_length=_MAX_TOKENS, do_sample=False,
                eos_token_id=stops, pad_token_id=self.tokenizer.pad_token_id,
            )
        tokens = output[0, prompt.shape[1]:]
        end = next((index for index, token in enumerate(tokens.tolist()) if token in stops), len(tokens))
        answer = self.tokenizer.decode(tokens[:end], skip_special_tokens=True)
        return _parse_output(answer, (window.end - window.start) / window.rate)

    def loss(self, path, window, target):
        import torch

        answer = _format_target(target, window)
        if not target.get("structure") and (window.start != 0 or window.end != sf.info(path).frames):
            raise ConfigError("SongPrep requires timed structure for partial audio windows; plain lyrics need full-song mode.")
        prompt = self._audio_prompt(path, window)
        tokens = self.tokenizer.encode(answer, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        if prompt.shape[1] + len(tokens) > _MAX_TOKENS:
            raise ConfigError("SongPrep audio and training target exceed the 8192-token context.")
        expected = torch.tensor([tokens], dtype=torch.long, device=self.device)
        input_ids = torch.cat((prompt, expected), dim=1)
        labels = torch.cat((torch.full_like(prompt, -100), expected), dim=1)
        return self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
