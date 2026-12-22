"""SongComposer generation (the generation half of training/songcomposer.py).

The model's own cache code expects legacy tuples and cannot run under transformers 5, so this is a
cache-free sampling loop: one full forward per new token. It uses upstream's `text_gen` settings -
temperature 1.0, top-k 50, top-p 0.8, repetition penalty 1.005 over every id already in the sequence -
and stops on `<eop>`, with `[UNUSED_TOKEN_145]` and `</s>` as fallbacks.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.songcomposer import validate_songcomposer_config
from arrietty.assets.songcomposer import variant_dir
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.songcomposer_data import generation_prompt
from arrietty.training.songcomposer_runtime import load_model, load_tokenizer
from arrietty.training.songcomposer_tuples import parse_melody, write_midi

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]

STOP_TOKENS = ("<eop>", "[UNUSED_TOKEN_145]")


def _adapter_dir(path: Path) -> Path:
    if (path / "adapter_config.json").is_file():
        return path
    candidates = sorted(path.glob("**/adapter_config.json"))
    if not candidates:
        raise ConfigError(f"No SongComposer adapter found under {path}")
    return candidates[-1].parent


def sample_next(logits: Any, seen: Any, *, temperature: float, top_k: int, top_p: float, repetition_penalty: float) -> int:
    """One token: repetition penalty on seen ids, then temperature, top-k and nucleus."""
    import torch

    logits = logits.float().clone()
    if repetition_penalty != 1.0 and seen.numel():
        picked = logits[seen]
        logits[seen] = torch.where(picked < 0, picked * repetition_penalty, picked / repetition_penalty)
    probabilities = torch.softmax(logits / temperature, dim=-1)
    k = top_k if top_k > 0 else probabilities.numel()
    top_values, top_ids = probabilities.topk(min(k, probabilities.numel()))
    keep = top_values.cumsum(0) - top_values < top_p
    keep[0] = True
    top_values, top_ids = top_values[keep], top_ids[keep]
    return int(top_ids[torch.multinomial(top_values / top_values.sum(), 1)])


def complete_melody_text(reply: str) -> str:
    """Drop a trailing tuple cut off by the token limit, so the parser sees only whole tuples."""
    body = reply.split("<eop>", 1)[0]
    if "<eop>" in reply:
        return body
    head, _, last = body.rpartition("|")
    fields = last.split(",")
    whole = len(fields) >= 4 and fields[3].strip().endswith(">")
    return body if whole else head


def pretrain_continuation_notes(seed: str, reply: str) -> tuple[list[Any], int]:
    """Parse an upstream paired-data continuation and require notes produced beyond the seed."""
    try:
        seed_notes = parse_melody(complete_melody_text(seed))
        notes = parse_melody(complete_melody_text(seed + reply))
    except ValueError as error:
        raise ConfigError(f"SongComposer pretrain continuation is not valid paired melody tuples ({error})") from error
    if not seed_notes:
        raise ConfigError("songcomposer-pretrain's continuation prefix contains no musical notes")
    if notes[:len(seed_notes)] != seed_notes:
        raise ConfigError("SongComposer pretrain generation changed its conditioning prefix")
    generated_notes = len(notes) - len(seed_notes)
    if generated_notes <= 0:
        raise ConfigError("SongComposer pretrain generation added no musical notes beyond its conditioning prefix")
    return notes, generated_notes


def generate_songcomposer(config: RunConfig, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from peft import PeftModel

    validate_songcomposer_config(config)
    section = config.songcomposer
    is_pretrain = config.trainer.model_variant == "songcomposer-pretrain"
    if is_pretrain:
        try:
            seed_notes = parse_melody(complete_melody_text(section.question))
        except ValueError as error:
            raise ConfigError(f"songcomposer-pretrain's continuation prefix is not valid paired melody tuples ({error})") from error
        if not seed_notes:
            raise ConfigError("songcomposer-pretrain's continuation prefix contains no musical notes")
    device = torch.device(config.trainer.device)
    random.seed(config.eval.seed)
    np.random.seed(config.eval.seed % (2**32))
    torch.manual_seed(config.eval.seed)

    checkpoint = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    tokenizer = load_tokenizer(checkpoint, config.trainer.model_variant)
    model = load_model(config, checkpoint, device)
    if config.eval.adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(_adapter_dir(config.eval.adapter_path)))
    model = model.to(device).eval()

    serialized_prompt = generation_prompt(section.question, config.trainer.model_variant)
    ids = tokenizer(serialized_prompt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(device)
    prompt_length = ids.shape[1]
    stop_ids = {tokenizer.convert_tokens_to_ids(token) for token in STOP_TOKENS} | {tokenizer.eos_token_id}
    eop = tokenizer.convert_tokens_to_ids("<eop>")
    generated: list[int] = []
    if getattr(config.trainer, "quantization_mode", "none") != "none":
        model.requires_grad_(False)
    with torch.no_grad(), optimize_loaded_model(model, config, device=device, log_event=log_event, mode="infer"):
        for _ in range(section.max_new_tokens):
            logits = model(input_ids=ids, use_cache=False).logits[0, -1]
            seen = torch.unique(ids[0])
            token = sample_next(logits, seen, temperature=section.temperature, top_k=section.top_k,
                                top_p=section.top_p, repetition_penalty=section.repetition_penalty)
            generated.append(token)
            ids = torch.cat([ids, torch.tensor([[token]], device=device)], dim=1)
            if token in stop_ids:
                break

    reply = tokenizer.decode(generated, skip_special_tokens=False)
    configured = config.eval.audio_output or (run_dir / "songcomposer.wav")
    wav = configured if configured.suffix else configured / "songcomposer.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.with_suffix(".reply.txt").write_text(reply, encoding="utf-8")
    try:
        if is_pretrain:
            notes, generated_notes = pretrain_continuation_notes(section.question, reply)
        else:
            notes = parse_melody(complete_melody_text(reply))
            generated_notes = len(notes)
    except ValueError as error:
        raise ConfigError(f"SongComposer's reply does not parse as melody tuples ({error}). The reply is at {wav.with_suffix('.reply.txt')}") from error
    if not notes:
        raise ConfigError(f"SongComposer's reply contains no melody. The reply is at {wav.with_suffix('.reply.txt')}")
    midi = write_midi(notes, wav.with_suffix(".mid"))

    import pretty_midi

    rendered = pretty_midi.PrettyMIDI(str(midi))
    if section.soundfont_path is not None:
        from midi2audio import FluidSynth

        FluidSynth(sound_font=str(section.soundfont_path)).midi_to_audio(str(midi), str(wav))
    else:
        sf.write(str(wav), rendered.synthesize(fs=44_100), 44_100, subtype="PCM_16")
    payload = {
        "path": str(wav), "midi": str(midi), "notes": len(notes), "generated_notes": generated_notes,
        "prompt_tokens": prompt_length,
        "new_tokens": len(generated), "ended_with_eop": bool(generated and generated[-1] == eop),
        "seconds": round(rendered.get_end_time(), 2),
    }
    log_event("info", "sample", "SongComposer wrote a melody.", payload)
    update_metrics(1, 1, {"output": str(wav), "notes": float(len(notes))})
