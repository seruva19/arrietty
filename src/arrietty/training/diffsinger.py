"""Gated LoRA on the original DiffSinger OpenCpop MIDI-B e2e release.

Source: https://github.com/MoonInTheRiver/DiffSinger at
4662c53a27a5ac662821eae23a7d71cfcff7356d (MIT).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.training import music_ar, music_vocal as vocal
from arrietty.config_base import ConfigError
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

REVISION = "4662c53a27a5ac662821eae23a7d71cfcff7356d"
ADAPTER_FORMAT = "arrietty-original-diffsinger-lora-v1"
OPENCPOP_PHONES = [
    "AP", "SP", "a", "ai", "an", "ang", "ao", "b", "c", "ch", "d", "e", "ei", "en", "eng", "er",
    "f", "g", "h", "i", "ia", "ian", "iang", "iao", "ie", "in", "ing", "iong", "iu", "j", "k",
    "l", "m", "n", "o", "ong", "ou", "p", "q", "r", "s", "sh", "t", "u", "ua", "uai", "uan",
    "uang", "ui", "un", "uo", "v", "van", "ve", "vn", "w", "x", "y", "z", "zh",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source(path: Path) -> None:
    for relative in ("LICENSE", "inference/svs/ds_e2e.py", "usr/diffsinger_task.py",
                     "data_gen/singing/binarize.py", "usr/configs/midi/e2e/opencpop/ds100_adj_rel.yaml"):
        if not (path / relative).is_file():
            raise ConfigError(f"DiffSinger source is missing {relative}")
    manifest = path / "DIFFSINGER_SOURCE.json"
    if manifest.is_file():
        from arrietty.diffsinger_source import verify_diffsinger_source
        try:
            verify_diffsinger_source(path)
        except RuntimeError as exc:
            raise ConfigError(str(exc)) from exc
    else:
        result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True)
        if result.stdout.strip() != REVISION:
            raise ConfigError(f"DiffSinger source must be pinned to {REVISION}")


@contextmanager
def _source(path: Path) -> Iterator[None]:
    validate_source(path)
    # The pinned HiFi-GAN/parallel-wavegan tree imports this historical
    # scipy.signal alias, removed from recent SciPy releases.
    import scipy.signal
    import librosa
    import numpy as np

    legacy_kaiser = getattr(scipy.signal, "kaiser", None)
    if legacy_kaiser is None:
        scipy.signal.kaiser = scipy.signal.windows.kaiser
    # The pinned source uses NumPy's removed scalar aliases. Keep them scoped
    # to its import/execution rather than changing the host process permanently.
    legacy_numpy = {name: getattr(np, name, None) for name in ("int", "float", "complex")}
    for name, replacement in (("int", int), ("float", float), ("complex", complex)):
        if legacy_numpy[name] is None:
            setattr(np, name, replacement)
    mel_filter = librosa.filters.mel
    def legacy_mel(*args: Any, **kwargs: Any) -> Any:
        names = ("sr", "n_fft", "n_mels", "fmin", "fmax", "htk", "norm", "dtype")
        kwargs.update(zip(names, args))
        return mel_filter(**kwargs)
    librosa.filters.mel = legacy_mel
    old = Path.cwd()
    old_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(path))
    os.chdir(path)
    try:
        yield
    finally:
        librosa.filters.mel = mel_filter
        if legacy_kaiser is None:
            delattr(scipy.signal, "kaiser")
        for name, prior in legacy_numpy.items():
            if prior is None:
                delattr(np, name)
        os.chdir(old)
        sys.path.remove(str(path))
        sys.dont_write_bytecode = old_dont_write_bytecode


def _checkpoint(path: Path, prefix: str) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    if not path.is_file():
        raise ConfigError(f"DiffSinger checkpoint is missing: {path}")
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    elif path.suffix == ".ckpt":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ConfigError(
                f"DiffSinger checkpoint cannot be loaded with weights_only=True: {path}; "
                "do not disable safe loading"
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
            raise ConfigError(f"DiffSinger checkpoint lacks a tensor state_dict: {path}")
        state = payload["state_dict"]
    else:
        raise ConfigError("DiffSinger checkpoints must be .ckpt or .safetensors")
    # Lightning acoustic/PE checkpoints use flat model.* keys, while the
    # released HiFi-GAN checkpoint stores a nested state_dict.model_gen map.
    if prefix in state and isinstance(state[prefix], dict):
        state = state[prefix]
    else:
        named = {key[len(prefix) + 1:]: value for key, value in state.items()
                 if key.startswith(prefix + ".")}
        if named:
            state = named
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ConfigError(f"DiffSinger checkpoint contains non-tensor weights: {path}")
    return state


def _model(hparams: dict[str, Any], phone_encoder: Any) -> Any:
    from usr.diff.shallow_diffusion_tts import GaussianDiffusion
    from usr.diffsinger_task import DIFF_DECODERS

    return GaussianDiffusion(
        phone_encoder=phone_encoder,
        out_dims=hparams["audio_num_mel_bins"],
        denoise_fn=DIFF_DECODERS[hparams["diff_decoder_type"]](hparams),
        timesteps=hparams["timesteps"], K_step=hparams["K_step"],
        loss_type=hparams["diff_loss_type"],
        spec_min=hparams["spec_min"], spec_max=hparams["spec_max"],
    )


def _hparams(section: Any, *, binary_dir: Path | None = None) -> dict[str, Any]:
    from utils.hparams import hparams, set_hparams

    hp = set_hparams("usr/configs/midi/e2e/opencpop/ds100_adj_rel.yaml", print_hparams=False)
    hp["vocoder_ckpt"] = str(section.vocoder_checkpoint.parent)
    hp["pe_ckpt"] = str(section.pitch_checkpoint)
    if binary_dir is not None:
        hp["raw_data_dir"] = str(section.raw_data_dir)
        hp["binary_data_dir"] = str(binary_dir)
        hp["num_workers"] = 0
    hparams.update(hp)
    return hp


def _inject(model: Any, config: Any) -> list[str]:
    import torch.nn as nn

    if vocal.enabled(config):
        targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith(("denoise_fn.", "fs2."))]
        if not all(any(n.startswith(prefix) for n in targets) for prefix in ("denoise_fn.", "fs2.")):
            raise ConfigError("DiffSinger requires diffusion and MIDI frontend projections")
        return music_ar.inject(model, config, targets).metadata["target_modules"]
    return _inject_legacy(model, config)


def _inject_legacy(model, config):
    import torch.nn as nn
    from arrietty.training.lora_utils import LoRALinear, freeze_module

    freeze_module(model)
    selected = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not name.startswith(("denoise_fn.", "fs2.")):
            continue
        parent = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], LoRALinear(module, rank=config.lora.rank,
                                              alpha=config.lora.alpha, dropout=config.lora.dropout,
                                              bias_mode="none"))
        selected.append(name)
    if not any(name.startswith("denoise_fn.") for name in selected) or not any(
            name.startswith("fs2.") for name in selected):
        raise ConfigError("DiffSinger release does not expose expected diffusion and MIDI frontend LoRA targets")
    return selected


def _lora_state(model: Any) -> dict[str, Any]:
    from arrietty.training.lora_utils import LoRALinear

    state = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[name + ".lora_A"] = module.lora_A
            state[name + ".lora_B"] = module.lora_B
    return state


def _save_adapter(path: Path, model: Any, config: Any, base_hash: str, step: int) -> None:
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = _lora_state(model)
    save_file({key: value.detach().cpu().contiguous() for key, value in state.items()},
              str(path / "adapter_model.safetensors"))
    metadata = {"format": ADAPTER_FORMAT, "source_revision": REVISION,
                "base_sha256": base_hash, "rank": config.lora.rank,
                "alpha": config.lora.alpha, "dropout": config.lora.dropout,
                "targets": sorted(key.removesuffix(".lora_A") for key in state if key.endswith(".lora_A")),
                "step": step}
    (path / "adapter_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _load_adapter(path: Path, model: Any, config: Any, base_hash: str) -> None:
    from safetensors.torch import load_file

    metadata = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    expected = _lora_state(model)
    if (metadata.get("format") != ADAPTER_FORMAT or metadata.get("source_revision") != REVISION
            or metadata.get("base_sha256") != base_hash
            or (metadata.get("rank"), metadata.get("alpha"), metadata.get("dropout"))
            != (config.lora.rank, config.lora.alpha, config.lora.dropout)
            or metadata.get("targets") != sorted(key.removesuffix(".lora_A") for key in expected
                                                      if key.endswith(".lora_A"))):
        raise ConfigError("DiffSinger adapter metadata/base mismatch")
    state = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    if state.keys() != expected.keys() or any(state[key].shape != expected[key].shape for key in state):
        raise ConfigError("DiffSinger adapter tensor inventory mismatch")
    with __import__("torch").no_grad():
        for key, value in state.items():
            expected[key].copy_(value)


def _phone_encoder(binary_dir: Path) -> Any:
    from utils.text_encoder import TokenTextEncoder

    vocab = json.loads((binary_dir / "phone_set.json").read_text(encoding="utf-8"))
    return TokenTextEncoder(None, vocab_list=vocab, replace_oov=",")


def _loaded_model(config: Any, phone_encoder: Any) -> tuple[Any, str]:
    from utils.hparams import hparams

    model = _model(hparams, phone_encoder)
    base = config.diffsinger.acoustic_checkpoint
    model.load_state_dict(_checkpoint(base, "model"), strict=True)
    identity = _sha256(base)
    return model, identity


def _optimization_blocks(model: Any) -> Any:
    """The pinned denoiser's homogeneous residual stack."""
    denoiser = getattr(model, "denoise_fn", model)
    blocks = getattr(denoiser, "residual_layers", None)
    if blocks is None:
        raise ConfigError("DiffSinger denoiser residual block layout changed")
    return tuple(blocks)


def _move_batch(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    import torch

    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def _align_pitch_frames(f0: Any, mel_length: int, left_padding: int) -> Any:
    """Preserve upstream zero-padding, trimming at most eight surplus tail frames.

    Parselmouth and librosa disagree slightly on terminal frame counts with
    newer versions. Upstream already allows an eight-frame discrepancy *after*
    padding, but np.pad raises before that assertion when right padding is
    negative. The shared time origin is retained by trimming only the tail.
    """
    import numpy as np

    right_padding = mel_length - len(f0) - left_padding
    if right_padding < -8:
        raise ConfigError(
            f"DiffSinger pitch/mel mismatch exceeds eight frames: right padding {right_padding}"
        )
    aligned = np.pad(f0, (left_padding, max(0, right_padding)), mode="constant")
    return aligned[:mel_length]


def _compat_get_pitch(wav: Any, mel: Any, hp: dict[str, Any]) -> tuple[Any, Any]:
    """Upstream pitch extraction with a bounded negative-right-padding guard."""
    from data_gen.tts import data_gen_utils

    hop = hp["hop_size"]
    if hop not in (128, 256):
        raise ConfigError("Original DiffSinger pitch extraction expects hop_size 128 or 256")
    sample_rate = hp["audio_sample_rate"]
    f0 = data_gen_utils.parselmouth.Sound(wav, sample_rate).to_pitch_ac(
        time_step=hop / sample_rate, voicing_threshold=0.6,
        pitch_floor=80, pitch_ceiling=750,
    ).selected_array["frequency"]
    aligned = _align_pitch_frames(f0, len(mel), 8 if hop == 128 else 4)
    return aligned, data_gen_utils.f0_to_coarse(aligned)


def train_diffsinger(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import torch
    from torch.utils.data import DataLoader

    source = config.diffsinger.source_dir
    if not (config.diffsinger.raw_data_dir / "transcriptions.txt").is_file():
        raise ConfigError("DiffSinger OpenCpop segments/transcriptions.txt is missing")
    config = vocal.prepare(config, run_dir)
    binary = run_dir / "binary_opencpop"
    binary.mkdir(parents=True, exist_ok=True)
    with _source(source):
        _hparams(config.diffsinger, binary_dir=binary)
        from data_gen.singing import binarize as singing_binarize
        from data_gen.singing.binarize import OpencpopBinarizer
        from usr.diffsinger_task import DiffSingerMIDITask, OpencpopDataset

        # Upstream otherwise builds an observed-subset, sorted vocabulary.
        # That can silently change the pretrained embedding token IDs.
        (binary / "phone_set.json").write_text(json.dumps(OPENCPOP_PHONES), encoding="utf-8")
        from utils.hparams import hparams

        hparams["reset_phone_dict"] = False

        class ReleaseVocabBinarizer(OpencpopBinarizer):
            def _phone_encoder(self) -> Any:
                observed = {ph for seq in self.item2ph.values() for ph in seq.split()}
                unknown = observed - set(OPENCPOP_PHONES)
                if unknown:
                    raise ConfigError(f"OpenCpop transcription has out-of-release phonemes: {sorted(unknown)}")
                return super()._phone_encoder()

        from data_gen.tts import base_binarizer as tts_base_binarizer

        original_get_pitch = singing_binarize.get_pitch
        original_mp_run = getattr(tts_base_binarizer, "chunked_multiprocess_run", None)

        def _compat_mp_run(map_func: Any, args: Any, num_workers: int | None = None, **kwargs: Any) -> Any:
            if num_workers is not None and num_workers <= 0:
                for item in args:
                    yield map_func(*item) if isinstance(item, (tuple, list)) else map_func(item)
                return
            assert original_mp_run is not None
            yield from original_mp_run(map_func, args, num_workers=num_workers, **kwargs)

        singing_binarize.get_pitch = _compat_get_pitch
        if original_mp_run is not None:
            tts_base_binarizer.chunked_multiprocess_run = _compat_mp_run
        try:
            ReleaseVocabBinarizer().process()
        finally:
            singing_binarize.get_pitch = original_get_pitch
            if original_mp_run is not None:
                tts_base_binarizer.chunked_multiprocess_run = original_mp_run
        if not (binary / "train_lengths.npy").is_file():
            raise ConfigError("DiffSinger binarization produced no train split")
        dataset = OpencpopDataset("train", shuffle=True)
        if len(dataset) == 0:
            raise ConfigError("DiffSinger training split is empty")
        loader = DataLoader(dataset, batch_size=config.trainer.batch_size, shuffle=True,
                            collate_fn=dataset.collater, num_workers=0)
        phone_encoder = _phone_encoder(binary)
        model, identity = _loaded_model(config, phone_encoder)
        _inject(model, config)
        device = torch.device(config.trainer.device)
        model.to(device).train()

        class LossBridge:
            add_dur_loss = DiffSingerMIDITask.add_dur_loss
            run_model = DiffSingerMIDITask.run_model

            def __init__(self) -> None:
                self.phone_encoder = phone_encoder
                self.sil_ph = phone_encoder.sil_phonemes()
                self.global_step = 0

        bridge = LossBridge()
        with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model)):
            optimizer = vocal.optimizer(model, config, (p for p in model.parameters() if p.requires_grad))
            average = music_ar.Average(model, config, optimizer)
            step = 0
            while step < config.diffsinger.max_steps:
                for batch in loader:
                    if step >= config.diffsinger.max_steps:
                        break
                    bridge.global_step = step
                    losses = bridge.run_model(model, _move_batch(batch, device))
                    loss = sum(losses.values())
                    if not torch.isfinite(loss):
                        raise ConfigError("DiffSinger loss became non-finite")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                                   config.trainer.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    update_metrics(step, 1, {"loss": float(loss.detach().cpu())})
        final = run_dir / "final_adapter"
        vocal.save(model, config, final, average, lambda: _save_adapter(final, model, config, identity, step),
                   base_sha256=identity, source_revision=REVISION, step=step)
        log_event("info", "diffsinger", "Saved DiffSinger LoRA adapter", {"step": step})


def generate_diffsinger(config: Any, *, run_dir: Path, log_event: Any, update_metrics: Any) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    del update_metrics
    with _source(config.diffsinger.source_dir):
        _hparams(config.diffsinger)
        from inference.svs.base_svs_infer import BaseSVSInfer
        from inference.svs.ds_e2e import DiffSingerE2EInfer
        from modules.fastspeech.pe import PitchExtractor
        from modules.hifigan.hifigan import HifiGanGenerator
        from utils.hparams import hparams, set_hparams
        from utils.text_encoder import TokenTextEncoder

        # The official raw-input frontend uses this fixed OpenCpop vocabulary.
        phone_encoder = TokenTextEncoder(None, vocab_list=OPENCPOP_PHONES, replace_oov=",")
        model, identity = _loaded_model(config, phone_encoder)

        def legacy(path):
            _inject_legacy(model, config)
            _load_adapter(path, model, config, identity)

        vocal.load(model, config, legacy, identity)
        device = torch.device(config.trainer.device)
        model.to(device).eval()
        pe = PitchExtractor().to(device)
        pe.load_state_dict(_checkpoint(config.diffsinger.pitch_checkpoint, "model"), strict=True)
        pe.eval()
        vocoder_hp = set_hparams(str(config.diffsinger.vocoder_config), global_hparams=False,
                                 print_hparams=False)
        vocoder = HifiGanGenerator(vocoder_hp).to(device)
        vocoder.load_state_dict(_checkpoint(config.diffsinger.vocoder_checkpoint, "model_gen"), strict=True)
        vocoder.remove_weight_norm()
        vocoder.eval()
        infer = object.__new__(DiffSingerE2EInfer)
        infer.device = device
        infer.model = model
        infer.pe = pe
        infer.vocoder = vocoder
        infer.ph_encoder = phone_encoder
        infer.spk_map = {"opencpop": 0}
        # Upstream input_to_batch constructs LongTensor(0) for speaker zero,
        # which creates an empty tensor instead of a scalar speaker ID.
        def input_to_batch(item: dict[str, Any]) -> dict[str, Any]:
            return {
                "txt_tokens": torch.tensor([item["ph_token"]], dtype=torch.long, device=device),
                "spk_ids": torch.tensor([[item["spk_id"]]], dtype=torch.long, device=device),
                "pitch_midi": torch.tensor(item["pitch_midi"], dtype=torch.long, device=device)[None],
                "midi_dur": torch.tensor(item["midi_dur"], dtype=torch.float32, device=device)[None],
                "is_slur": torch.tensor(item["is_slur"], dtype=torch.long, device=device)[None],
            }

        infer.input_to_batch = input_to_batch
        payload = json.loads(config.diffsinger.input_json.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("input_type") != "phoneme":
            raise ConfigError("DiffSinger input_json must be one phoneme-level OpenCpop input object")
        required = ("text", "ph_seq", "note_seq", "note_dur_seq", "is_slur_seq")
        if any(not isinstance(payload.get(key), str) or not payload[key] for key in required):
            raise ConfigError("DiffSinger phoneme input requires text, ph_seq, note_seq, note_dur_seq, is_slur_seq")
        columns = {key: payload[key].split() for key in required[1:]}
        if len({len(values) for values in columns.values()}) != 1:
            raise ConfigError("DiffSinger phoneme, note, duration and slur token counts must match")
        if set(columns["ph_seq"]) - set(OPENCPOP_PHONES):
            raise ConfigError("DiffSinger input contains phonemes outside the release vocabulary")
        try:
            durations = [float(value) for value in columns["note_dur_seq"]]
        except ValueError as exc:
            raise ConfigError("DiffSinger note durations must be numeric") from exc
        if any(not np.isfinite(value) or value <= 0 for value in durations):
            raise ConfigError("DiffSinger note durations must be finite and positive")
        if set(columns["is_slur_seq"]) - {"0", "1"}:
            raise ConfigError("DiffSinger slur markers must be 0 or 1")
        freeze_loaded_model(model)
        with vocal.stack(model, config, identity), optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: _optimization_blocks(model), mode="generate"), torch.inference_mode():
            item = BaseSVSInfer.preprocess_input(infer, payload, input_type="phoneme")
            if item is None:
                raise ConfigError("DiffSinger phoneme/MIDI input is inconsistent")
            wav = DiffSingerE2EInfer.forward_model(infer, item)
        if not np.isfinite(wav).all() or wav.size == 0:
            raise ConfigError("DiffSinger generated invalid audio")
        path = config.eval.audio_output or run_dir / "diffsinger.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav, hparams["audio_sample_rate"])
        log_event("info", "diffsinger", "Generated DiffSinger WAV", {"path": str(path)})
