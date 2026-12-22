"""Bridges to the documented upstream singing CLIs."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from arrietty.config import ConfigError
from arrietty.configs.audio_midi import SOULX_SVC
from arrietty.training.audio_midi import _input
from arrietty.training.vocal import NOTE_VALUES, midi_score

SOULX_MODELS = {"soulx_singer_base": "model.pt", SOULX_SVC: "model-svc.pt"}
VOCALRENDER_MODELS = {"vocalrender_base": "VocalRender", "vocalrender_pro": "VocalRender-Pro"}
SOULX_PREPROCESS = "pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"
VOCALRENDER_SCRIPT = "scripts/infer_vocalrender_svs_single.py"
SEEDED_RUN = (
    "import random, runpy, sys\nimport numpy as np\nimport torch\n"
    "try:\n"
    " import transformers as _tf\n"
    " _LC = getattr(_tf, 'LlamaConfig', None)\n"
    " if _LC is not None:\n"
    "  _orig_lc = _LC.__init__\n"
    "  _LC_POS = ('vocab_size','hidden_size','intermediate_size','num_hidden_layers',"
    "'num_attention_heads','num_key_value_heads','hidden_act','max_position_embeddings',"
    "'initializer_range','rms_norm_eps','use_cache','pad_token_id','bos_token_id','eos_token_id')\n"
    "  def _compat_lc(self, *a, **kw):\n"
    "   for k, v in zip(_LC_POS, a): kw.setdefault(k, v)\n"
    "   return _orig_lc(self, **kw)\n"
    "  _LC.__init__ = _compat_lc\n"
    " from transformers.models.llama import modeling_llama as _ml\n"
    " _LRE = getattr(_ml, 'LlamaRotaryEmbedding', None)\n"
    " def _ensure_pe(mod, hs, pos_ids, pe):\n"
    "  if pe is not None or _LRE is None: return pe\n"
    "  cfg = getattr(mod, 'config', None) or getattr(getattr(mod, 'self_attn', None), 'config', None)\n"
    "  if cfg is None: return pe\n"
    "  re_mod = getattr(mod, '_arrietty_rotary_emb', None)\n"
    "  if re_mod is None:\n"
    "   re_mod = _LRE(config=cfg)\n"
    "   setattr(mod, '_arrietty_rotary_emb', re_mod)\n"
    "  re_mod = re_mod.to(hs.device)\n"
    "  if pos_ids is None:\n"
    "   pos_ids = torch.arange(hs.shape[1], device=hs.device).unsqueeze(0)\n"
    "  return re_mod(hs, pos_ids)\n"
    " for _cls_name in ('LlamaDecoderLayer', 'LlamaAttention'):\n"
    "  _cls = getattr(_ml, _cls_name, None)\n"
    "  if _cls is not None:\n"
    "   def _wrap_fwd(_orig, _is_attn):\n"
    "    def _fwd(self, hidden_states, *a, **kw):\n"
    "     _v4 = _is_attn and 'position_embeddings' not in kw and ('past_key_value' in kw or 'use_cache' in kw)\n"
    "     if kw.get('position_embeddings') is None:\n"
    "      if _is_attn and len(a) >= 1 and a[0] is not None:\n"
    "       pass\n"
    "      else:\n"
    "       pe = _ensure_pe(self, hidden_states, kw.get('position_ids'), None)\n"
    "       if pe is not None:\n"
    "        if _is_attn and len(a) >= 1:\n"
    "         a = (pe,) + a[1:]\n"
    "        else:\n"
    "         kw['position_embeddings'] = pe\n"
    "     _out = _orig(self, hidden_states, *a, **kw)\n"
    "     if _v4 and isinstance(_out, tuple) and len(_out) == 2:\n"
    "      return (_out[0], _out[1], kw.get('past_key_value'))\n"
    "     return _out\n"
    "    return _fwd\n"
    "   _cls.forward = _wrap_fwd(_cls.forward, _cls_name == 'LlamaAttention')\n"
    "except Exception: pass\n"
    "sys.argv = sys.argv[1:]; seed = int(sys.argv.pop(0)); mode = sys.argv.pop(0); "
    "random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed); "
    "target = sys.argv[0]; "
    "runpy.run_module(target, run_name='__main__', alter_sys=True) if mode == 'module' "
    "else runpy.run_path(target, run_name='__main__')"
)


def _directory(path, label):
    if path is None or not path.is_dir():
        raise ConfigError(f"Provide a local {label} directory.")
    return path.resolve()


def native_preflight(config):
    settings = config.audio_midi
    backend, variant = config.trainer.backend, config.trainer.model_variant
    if backend == "humaneness_sv":
        checkpoint = _directory(settings.native_checkpoint, "Humaneness snapshot")
        source = _directory(settings.upstream_source or checkpoint, "Humaneness inference source")
        _input(source / "infer.py", "Humaneness snapshot inference script")
        _input(checkpoint / "config.json", "Humaneness model configuration")
        _directory(settings.codec_path, "MOSS Audio Tokenizer")
        return source, checkpoint

    source = _directory(settings.upstream_source, "upstream source")
    checkpoint = settings.native_checkpoint
    if backend == "vocalrender":
        checkpoint = _directory(checkpoint, "VocalRender checkpoint")
        if (checkpoint / VOCALRENDER_MODELS[variant]).is_dir():
            checkpoint = checkpoint / VOCALRENDER_MODELS[variant]
        _input(checkpoint / "config.json", "VocalRender model configuration")
        _input(source / VOCALRENDER_SCRIPT, "VocalRender inference script")
    else:
        if checkpoint is not None and checkpoint.is_dir():
            checkpoint = checkpoint / SOULX_MODELS[variant]
        checkpoint = _input(checkpoint, "SoulX checkpoint").resolve()
        _input(source / "soulxsinger/config/soulxsinger.yaml", "SoulX configuration")
        if variant == SOULX_SVC:
            _input(source / SOULX_PREPROCESS, "SoulX RMVPE weights")
            _input(source / "preprocess/pipeline.py", "SoulX F0 extraction module")
            _input(source / "cli/inference_svc.py", "SoulX SVC inference module")
        else:
            _input(source / "cli/inference.py", "SoulX SVS inference module")
            _input(source / "soulxsinger/utils/phoneme/phone_set.json", "SoulX phone set")
    return source, checkpoint


def _launch(config, source, target, args, *, module=False):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"}
    device = str(config.trainer.device)
    if config.trainer.backend == "humaneness_sv" and device.startswith("cuda:"):
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), str(source / "src"), env.get("PYTHONPATH"))))
    command = [sys.executable, "-c", SEEDED_RUN, str(config.eval.seed),
               "module" if module else "script", str(target), *(str(arg) for arg in args)]
    try:
        subprocess.run(command, cwd=source, env=env, check=True, timeout=900, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        tail = f"\n{detail[-800:]}" if detail else ""
        raise ConfigError(f"{config.trainer.backend} upstream inference failed: {exc}{tail}") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"{config.trainer.backend} upstream inference failed: {exc}") from exc


def _lead_midi(path):
    notes, bpm = midi_score(path)
    if any(left[1] > right[0] + 1e-8 for left, right in zip(notes, notes[1:])):
        raise ConfigError("Provide a monophonic lead MIDI or an upstream aligned score.")
    return notes, bpm


def vocalrender_score(settings):
    if settings.score_path is not None:
        path = _input(settings.score_path, "aligned VocalRender score")
        try:
            score = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(score, list):
                score, = score
            words, pitch, note, alignment, bpm = (
                score[key] for key in ("word", "pitch", "note", "pitch2word", "bpm")
            )
            if (not words or not pitch or not len(pitch) == len(note) == len(alignment)
                    or not 1 <= bpm <= 256 or any(n not in NOTE_VALUES for n in note)
                    or any(not isinstance(p, int) or not 0 <= p <= 127 for p in pitch)
                    or any(not isinstance(i, int) or not 0 <= i < len(words) for i in alignment)):
                raise ValueError("invalid score fields")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            raise ConfigError("Supply a VocalRender score JSON containing one aligned item.") from exc
        return {**score, "item_name": "arrietty"}

    notes, bpm = _lead_midi(settings.midi_path)
    bpm = min(256, max(1, bpm))
    words = settings.lyrics.split()
    if not words or len(words) > len(notes):
        raise ConfigError("Provide a whitespace-separated lyric token per MIDI note, or an aligned VocalRender score.")
    pitch, duration, alignment, syllables = [], [], [], []
    previous_end = 0.0
    last_word = -1
    for index, (start, end, number) in enumerate(notes):
        if start - previous_end > 0.03:
            syllables.append("SP")
            pitch.append(0)
            alignment.append(len(syllables) - 1)
            duration.append(_note_value(start - previous_end, bpm))
            last_word = -1
        word = index * len(words) // len(notes)
        if word != last_word:
            syllables.append(words[word])
            last_word = word
        pitch.append(number)
        duration.append(_note_value(end - start, bpm))
        alignment.append(len(syllables) - 1)
        previous_end = end
    return {"item_name": "arrietty", "word": syllables, "pitch": pitch, "note": duration,
            "pitch2word": alignment, "bpm": bpm}


def _note_value(seconds, bpm):
    return min(NOTE_VALUES, key=lambda token: abs(seconds * bpm / 60 - NOTE_VALUES[token]))


def _soulx(config, source, checkpoint, scratch):
    settings = config.audio_midi
    device = config.trainer.device
    reference = _input(settings.reference_audio, "timbre reference WAV").resolve()
    args = ["--device", device, "--model_path", checkpoint, "--save_dir", scratch]
    if config.trainer.model_variant == SOULX_SVC:
        vocal = _input(settings.source_audio, "source vocals").resolve()
        for name, audio in (("prompt", reference), ("target", vocal)):
            directory = scratch / name
            _launch(config, source, "preprocess.pipeline", [
                "--device", device, "--audio_path", audio, "--save_dir", directory,
                "--vocal_sep", "False", "--midi_transcribe", "False",
            ], module=True)
            args.extend([f"--{name}_wav_path", directory / "vocal.wav",
                         f"--{name}_f0_path", directory / "vocal_f0.npy"])
        target = "cli.inference_svc"
    else:
        args.extend(["--prompt_wav_path", reference,
                     "--prompt_metadata_path", _input(settings.reference_score, "reference alignment JSON").resolve(),
                     "--target_metadata_path", _input(settings.score_path, "aligned lyric and melody JSON").resolve(),
                     "--control", "score"])
        target = "cli.inference"
    _launch(config, source, target, args, module=True)
    return scratch / "generated.wav"


def _humaneness(config, source, checkpoint, scratch, output):
    settings = config.audio_midi
    lyric = settings.lyrics.strip()
    prompt = scratch / "prompt.txt"
    prompt.write_text(f"GENERAL: {settings.prompt}\nSCRIPT:\n{lyric or 'Sing on la and loo.'}\n", encoding="utf-8")
    args = ["--model", checkpoint, "--language", "en" if lyric else "zxx", "--text", lyric, "--prompt-file", prompt,
            "--seed", config.eval.seed, "--codec", settings.codec_path.resolve(), "--output", output]
    if settings.reference_audio is not None:
        args.extend(["--reference-wav", _input(settings.reference_audio, "timbre reference WAV").resolve()])
    if settings.midi_path is not None:
        notes, _ = _lead_midi(settings.midi_path)
        if notes[-1][1] > 60:
            raise ConfigError("Humaneness supports a melody of up to 60 seconds.")
        tokens = ["<BOS>"]
        tick = 0
        for start, end, pitch in notes:
            for time, event in ((start, "ON"), (end, "OFF")):
                elapsed = round(time * 100) - tick
                while elapsed > 0:
                    shift = min(elapsed, 100)
                    tokens.append(f"<TIME_SHIFT_{shift}>")
                    tick += shift
                    elapsed -= shift
                tokens.append(f"<NOTE_{event}_{pitch}>")
        score = scratch / "melody.txt"
        score.write_text("\n".join([*tokens, "<EOS>"]) + "\n", encoding="utf-8")
        args.extend(["--midi-file", score, "--seconds", max(1, notes[-1][1])])
    else:
        args.extend(["--seconds", 6])
    _launch(config, source, source / "infer.py", args)


def native_render(config, scratch):
    settings = config.audio_midi
    source, checkpoint = native_preflight(config)
    backend = config.trainer.backend
    output = scratch / "native.wav"
    if backend == "soulx_singer":
        output = _soulx(config, source, checkpoint, scratch)
    elif backend == "vocalrender":
        score = scratch / "score.json"
        score.write_text(json.dumps([vocalrender_score(settings)], ensure_ascii=False), encoding="utf-8")
        reference = _input(settings.reference_audio, "timbre reference WAV").resolve()
        _launch(config, source, source / VOCALRENDER_SCRIPT, [
            "--ckpt_dir", checkpoint, "--device", config.trainer.device, "--json_file", score,
            "--item_name", "arrietty", "--prompt_audio", reference, "--output", output,
        ])
    else:
        _humaneness(config, source, checkpoint, scratch, output)
    return _input(output, "upstream output WAV")
