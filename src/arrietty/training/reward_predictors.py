"""Lazy optional neural reward model adapters."""

import importlib
import io
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from arrietty.config_base import ConfigError
from arrietty.training import music_dataset_prep as dsp


def _wer(reference, prediction):
    import re

    def tokens(text):
        return re.findall(r"\w+", re.sub(r"\[[^\]]*\]", " ", text.casefold()))

    words = tokens(reference)
    row = list(range(len(words) + 1))
    for i, word in enumerate(tokens(prediction), 1):
        next_row = [i]
        for j, target in enumerate(words):
            next_row.append(min(next_row[-1] + 1, row[j + 1] + 1, row[j] + (word != target)))
        row = next_row
    return row[-1] / max(1, len(words))


def _cosine(a, b):
    return float(F.cosine_similarity(torch.as_tensor(a).float(), torch.as_tensor(b).float(), dim=-1).mean())


def _safe_clap_globals() -> list[object]:
    """Return safe numpy serialization primitives needed to load laion-clap under weights_only=True."""
    allowed: list[object] = []
    for mod_name in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in ("scalar", "_reconstruct"):
            obj = getattr(mod, attr, None)
            if obj is not None:
                allowed.append(obj)
    allowed.extend((np.dtype, np.ndarray))
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for attr in dir(dtypes_mod):
            obj = getattr(dtypes_mod, attr, None)
            if isinstance(obj, type):
                allowed.append(obj)
    return list(dict.fromkeys(allowed))


_CLAP_LOAD_LOCK = threading.RLock()


def _load_laion_clap_ckpt(model) -> None:
    """Load a laion-clap checkpoint with PyTorch 2.6+ safe_globals and transformers>=4.31 compat."""
    import contextlib

    # PyTorch's torch.serialization.safe_globals mutates a process-global allowlist set
    # (_marked_safe_globals_set) and removes entries on __exit__; serialize concurrent
    # CLAP loads (including capturing and restoring inner.load_state_dict) so neither
    # thread can strip numpy globals or capture another thread's temporary wrapper.
    with _CLAP_LOAD_LOCK:
        inner = getattr(model, "model", None)
        orig_load_sd = getattr(inner, "load_state_dict", None)

        def _compat_load_sd(state_dict, *args, **kwargs):
            if isinstance(state_dict, dict) and "text_branch.embeddings.position_ids" in state_dict:
                expected = set(inner.state_dict().keys()) if hasattr(inner, "state_dict") else set()
                if expected and "text_branch.embeddings.position_ids" not in expected:
                    state_dict = {
                        k: v for k, v in state_dict.items() if k != "text_branch.embeddings.position_ids"
                    }
            return orig_load_sd(state_dict, *args, **kwargs)

        safe_globals_fn = getattr(getattr(torch, "serialization", None), "safe_globals", None)
        get_safe_globals_fn = getattr(getattr(torch, "serialization", None), "get_safe_globals", None)
        if callable(safe_globals_fn):
            existing = set(get_safe_globals_fn()) if callable(get_safe_globals_fn) else set()
            to_add = [g for g in _safe_clap_globals() if g not in existing]
            safe_ctx = safe_globals_fn(to_add) if to_add else contextlib.nullcontext()
        else:
            safe_ctx = contextlib.nullcontext()
        if inner is not None and callable(orig_load_sd):
            inner.load_state_dict = _compat_load_sd
        try:
            with safe_ctx:
                model.load_ckpt()
        finally:
            if inner is not None and callable(orig_load_sd):
                inner.load_state_dict = orig_load_sd


def load_predictor(name, package, device, *, allow_non_commercial=False):
    module = importlib.import_module(package)
    if name in ("tunejury", "tunejury_full"):
        if name == "tunejury_full" and not allow_non_commercial:
            raise ConfigError("tunejury_full (CC-BY-NC-4.0) requires allow_non_commercial_rewards=True")
        default_ckpt = "tunejury.pt" if (name == "tunejury_full" and allow_non_commercial) else "A1_clap_audio_only.pt"
        env_ckpt = os.environ.get("TUNEJURY_CHECKPOINT", "")
        checkpoint = Path(env_ckpt) if env_ckpt else Path(default_ckpt)
        # Strict allowlist: only A1_clap_audio_only.pt is Apache-2.0; all other TuneJury checkpoints require NC consent.
        if name == "tunejury" and checkpoint.name != "A1_clap_audio_only.pt" and not allow_non_commercial:
            raise ConfigError(
                f"{checkpoint.name} is not allowlisted as Apache-2.0; set allow_non_commercial_rewards=True "
                "or use A1_clap_audio_only.pt"
            )
        if callable(getattr(module, "score", None)):
            return lambda x: module.score(x, checkpoint=str(checkpoint), device=device)
        if not checkpoint.is_file():
            raise ConfigError(
                f"Set TUNEJURY_CHECKPOINT to local TuneJury weights (default Apache-2.0 {default_ckpt})"
            )
        if callable(getattr(module, "Scorer", None)):
            scorer_cls = module.Scorer
            if callable(getattr(scorer_cls, "from_pretrained", None)):
                scorer = scorer_cls.from_pretrained(str(checkpoint), device=device)
            else:
                scorer = scorer_cls(str(checkpoint), device=device)
            if callable(getattr(scorer, "score_waveform", None)):
                return lambda x: scorer.score_waveform(x, dsp.RATE)
            if callable(getattr(scorer, "score", None)):
                return lambda x: scorer.score(x)
            return lambda x: scorer(x)
        if callable(getattr(module, "load_scorer", None)):
            scorer = module.load_scorer(str(checkpoint), device=device)
            return lambda x: scorer(x)
        raise ConfigError("Installed tunejury package lacks Scorer, score(), or load_scorer()")
    if name == "audiobox":
        predictor = importlib.import_module(package + ".infer").initialize_predictor()
        if hasattr(predictor, "model"):
            predictor.device = torch.device(device)
            predictor.model.to(predictor.device)
        return lambda x: predictor.forward([{"path": x, "sample_rate": dsp.RATE}])[0]
    if name == "whisper_wer":
        model = module.WhisperModel("small", device=device, compute_type="int8")

        def transcribe(x, lyrics):
            mono = F.avg_pool1d(x.mean(0)[None, None], 3).flatten().numpy()
            segments, _ = model.transcribe(mono)
            return _wer(lyrics, " ".join(s.text for s in segments))

        return transcribe
    if name == "vocal_per":
        model = module.WhisperModel("small", device=device, compute_type="int8")

        def transcribe_for_per(x, _lyrics=""):
            mono = F.avg_pool1d(x.mean(0)[None, None], 3).flatten().numpy()
            segments, _ = model.transcribe(mono)
            return " ".join(s.text for s in segments)

        return transcribe_for_per
    if name == "muq_mulan":
        model = module.MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").float().eval().to(device)

        def mulan(x, prompt):
            mono = F.avg_pool1d(x.mean(0)[None, None], 2)[0].to(device)
            with torch.autocast(device_type=torch.device(device).type, enabled=False):
                return _cosine(model(wavs=mono.float()), model(texts=[prompt]))

        return mulan
    if name == "songeval":
        if callable(getattr(module, "score", None)):
            return module.score
        checkpoint = Path(os.environ.get("SONGEVAL_CHECKPOINT", ""))
        if not checkpoint.is_file():
            raise ConfigError("Set SONGEVAL_CHECKPOINT to the local SongEval checkpoint")
        engine = importlib.import_module("songeval.eval").Synthesizer(
            str(checkpoint), "", str(checkpoint.parent), use_cpu=device == "cpu"
        )
        engine.setup()

        def song(x):
            mono = F.avg_pool1d(x.mean(0)[None, None], 2)[0].to(engine.device)
            features = engine.muq(mono, output_hidden_states=True)["hidden_states"][6]
            return engine.model(features).float().mean().item()

        return song
    if package == "laion_clap":
        model = module.CLAP_Module(enable_fusion=False, device=device)
        _load_laion_clap_ckpt(model)
        return lambda x, prompt: _cosine(
            model.get_audio_embedding_from_data(x.mean(0, keepdim=True).numpy()),
            # laion-clap==1.1.4 squeezes single-item text batches to 1D, breaking RobertaModel.
            model.get_text_embedding([prompt, ""])[:1],
        )
    model = module.CLAP(version="2023", use_cuda=device.startswith("cuda"))

    def microsoft(x, prompt):
        stream = io.BytesIO()
        sf.write(stream, x.mean(0).numpy(), dsp.RATE, format="WAV")
        stream.seek(0)
        return _cosine(model.get_audio_embeddings([stream]), model.get_text_embeddings([prompt]))

    return microsoft
