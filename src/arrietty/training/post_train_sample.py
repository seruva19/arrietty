from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

from arrietty.config import ConfigError, RunConfig


BUILTIN_SAMPLING_BACKENDS = {"diffrhythm2", "funmusic", "muse"}


def _first_manifest_prompts(config: RunConfig) -> tuple[str, str, str]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        return "instrumental electronic music", "[Instrumental]", ""
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle), {})
    style_keys = ("caption", "descriptions", "style_prompt", "tags", "genre", "title")
    lyric_keys = ("lyrics", "segmented_lyrics", "text")
    style = next((str(row.get(key) or "").strip() for key in style_keys if str(row.get(key) or "").strip()), "instrumental electronic music")
    lyrics = next((str(row.get(key) or "").strip() for key in lyric_keys if str(row.get(key) or "").strip()), "[Instrumental]")
    audio = str(row.get("audio_path") or row.get("path") or "").strip()
    if audio and not Path(audio).is_absolute():
        audio = str((manifest.parent / audio).resolve())
    lyric_path = Path(lyrics)
    if lyric_path.is_file():
        lyrics = lyric_path.read_text(encoding="utf-8")
    return style, lyrics, audio


def _adapter_path(config: RunConfig, run_dir: Path) -> Path | None:
    backend = config.trainer.backend
    candidates = {
        "acestep": (run_dir / "final",),
        "acemusic_flash": (run_dir / "final_adapter",),
        "songbloom": (run_dir / "final_adapter",),
        "folkrnn": (run_dir / "final_adapter",),
        "audiox": (run_dir / "final_adapter",),
        "diffsinger": (run_dir / "final_adapter",),
        "gansynth": (run_dir / "final_adapter",),
        "jukebox": (run_dir / "final_adapter",),
        "lada_band": (run_dir / "final_adapter",),
        "mulacover": (run_dir / "final_adapter",),
        "musegran": (run_dir / "final_adapter",),
        "musicon_gen": (run_dir / "final_adapter",),
        "nsynth": (run_dir / "final_adapter",),
        "phraseldm": (run_dir / "final_adapter",),
        "rule_guided_music": (run_dir / "final_adapter",),
        "ultimate_drums": (run_dir / "final_adapter",),
        "vidmuse": (run_dir / "final_adapter",),
        "ezaudio": (run_dir / "final_adapter",),
        "deepafx_st": (run_dir / "final_adapter",),
        "songgeneration": (run_dir / "final_adapter",),
        "yue": (run_dir / "final_adapter",),
        "yue2": (run_dir / "final_adapter",),
        "diffrhythm2": (run_dir / "final_adapter",),
        "funmusic": (run_dir / "final_adapter",),
        "muse": (run_dir / "final_adapter",),
        "shao": (run_dir / "final_adapter",),
        "heartlib": (run_dir / "final_adapter",),
        "musicgen": (run_dir / "final_adapter",),
        "songgen": (run_dir / "final_adapter",),
        "openmusic": (run_dir / "final_adapter",),
        "mustango": (run_dir / "final_adapter",),
        "fluxmusic": (run_dir / "final_adapter",),
        **{name: (run_dir / "final_adapter",) for name in ("audioldm", "audioldm2", "tango", "tango2")},
        **{name: (run_dir / "final_adapter",) for name in ("jasco", "magnet", "musicgen_style", "audiogen")},
        "diffrhythm": (run_dir / "final_adapter",),
        "minimax_music3": (run_dir / "final_adapter",),
        "stable_audio_open": (run_dir / "final_adapter",),
        "versband": (run_dir / "final_adapter",),
        "notagen": (run_dir / "final_adapter",),
        "midi_llm": (run_dir / "final_adapter",),
        "mupt": (run_dir / "final_adapter",),
        "musemorphose": (run_dir / "final_adapter",),
        "riffusion": (run_dir / "final_adapter",),
        "pop2piano": (run_dir / "final_adapter",),
        "anticipatory": (run_dir / "final_adapter",),
        "dance_diffusion": (run_dir / "final_adapter",),
        "spectrogram_diffusion": (run_dir / "final_adapter",),
        "vampnet": (run_dir / "final_adapter",),
        "coconet": (run_dir / "final_adapter",),
        "seedvc": (run_dir / "final_adapter",),
        "textune": (run_dir / "final_adapter",),
        "tunesformer": (run_dir / "final_adapter",),
        "themetransformer": (run_dir / "final_adapter",),
        "melodyt5": (run_dir / "final_adapter",),
        "text2score": (run_dir / "final_adapter",),
        "sonicmaster": (run_dir / "final_adapter",),
        "orpheus": (run_dir / "final_adapter",),
        "giantmusic": (run_dir / "final_adapter",),
        "chatmusician": (run_dir / "final_adapter",),
        "llambada": (run_dir / "final_adapter",),
        "songcomposer": (run_dir / "final_adapter",),
        "songecho": (run_dir / "final_adapter",),
        "tangoflux": (run_dir / "final_adapter",),
        "lumina_t2music": (run_dir / "final_adapter",),
        "mlp_singer": (run_dir / "final_adapter",),
        "ddsp_svc": (run_dir / "final_adapter",),
        "composers_assistant": (run_dir / "final_adapter",),
        "stylesinger": (run_dir / "final_adapter",),
        "anyaccomp": (run_dir / "final_adapter",),
        "yingmusic_singer": (run_dir / "final_adapter",),
        "yingmusic_singer_v1": (run_dir / "final_adapter",),
        "ddsp_timbre": (run_dir / "final_adapter",),
        "midi_ddsp": (run_dir / "final_adapter",),
        "ddsp_piano": (run_dir / "final_adapter",),
        "prompt_singer": (run_dir / "final_adapter",),
        "musecoco": (run_dir / "final_adapter",),
        "m2ugen": (run_dir / "final_adapter",),
        "rave": (run_dir / "final_adapter",),
        "rift_svc": (run_dir / "final_adapter",),
        "hq_svc": (run_dir / "final_adapter",),
        "samoye_svc": (run_dir / "final_adapter",),
        "freesvc": (run_dir / "final_adapter",),
        "fish_diffusion": (run_dir / "final_adapter",),
        "rvc": (run_dir / "final_adapter",),
        "nnsvs": (run_dir / "final_adapter",),
        "magenta_rnn": (run_dir / "final_adapter",),
        "notochord": (run_dir / "final_adapter",),
        "aria": (run_dir / "final_adapter",),
        "music_transformer": (run_dir / "final_adapter",),
        "musika": (run_dir / "final_adapter",),
        "arranger": (run_dir / "final_adapter",),
        "musicvae": (run_dir / "final_adapter",),
        "ming_omni_tts": (run_dir / "final_adapter",),
        "tcsinger": (run_dir / "final_adapter",),
        "espnet_svs": (run_dir / "final_adapter",),
        "musicldm": (run_dir / "final_adapter",),
        "moonbeam": (run_dir / "final_adapter",),
        "musecontrollite": (run_dir / "final_adapter",),
        "tria": (run_dir / "final_adapter",),
        "midigpt": (run_dir / "final_adapter",),
        "acestep_captioner": (run_dir / "final_adapter",),
        "moss_music": (run_dir / "final_adapter",),
        "music_flamingo": (run_dir / "final_adapter",),
        "audio_flamingo_3": (run_dir / "final_adapter",),
        "qwen3_omni_30b": (run_dir / "final_adapter",),
        "laion_music_whisper": (run_dir / "final_adapter",),
        "sonicverse": (run_dir / "final_adapter",),
        "futga": (run_dir / "final_adapter",),
        "blap": (run_dir / "final_adapter",),
        "lp_music_caps": (run_dir / "final_adapter",),
        "musilingo": (run_dir / "final_adapter",),
        "songprep": (run_dir / "final_adapter",),
        "songformer": (run_dir / "final_adapter",),
        "tempo_rl_music": (run_dir / "final_adapter",),
        "mufun": (run_dir / "final_adapter",),
    }.get(backend, ())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if backend == "stable_audio3":
        checkpoints = sorted(run_dir.rglob("*.ckpt"), key=lambda path: path.stat().st_mtime, reverse=True)
        return checkpoints[0] if checkpoints else None
    if backend == "diffrhythm2":
        checkpoints = sorted((run_dir / "checkpoints").glob("step-*/lora.pt"), reverse=True)
        return checkpoints[0] if checkpoints else None
    if backend == "heartlib":
        checkpoints = sorted((run_dir / "checkpoints").glob("step-*/lora.pt"), reverse=True)
        return checkpoints[0] if checkpoints else None
    return None


def _first_manifest_midi(config: RunConfig) -> Path:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("MIDI-GPT post-train sampling requires its training manifest.")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle), {})
    value = str(row.get(config.midigpt.midi_column) or "").strip()
    path = Path(value)
    if value and not path.is_absolute():
        path = (manifest.parent / path).resolve()
    if not value or not path.is_file():
        raise ConfigError("MIDI-GPT post-train sampling requires an existing MIDI from the training manifest.")
    return path


def _rift_svc_sample_section(config: RunConfig, adapter: Path):
    section = config.rift_svc
    listed = None
    if section.source_path is None or not section.speaker:
        from arrietty.training.rift_svc_data import read_clips

        listed = read_clips(config)
    source = section.source_path or listed[0][0]
    speaker = section.speaker or listed[0][1]
    settings = adapter / "adapter_config.json"
    if settings.is_file():
        payload = json.loads(settings.read_text(encoding="utf-8"))
        trained_speakers = {str(name) for name in payload.get("spk2idx", {})}
        if speaker and speaker not in trained_speakers:
            raise ConfigError(
                f"rift_svc.speaker {speaker!r} is not one of the trained speakers {sorted(trained_speakers)}"
            )
    if not Path(source).is_file():
        raise ConfigError(f"RIFT-SVC post-train sampling source does not exist: {source}")
    return replace(section, source_path=Path(source), speaker=speaker)


def _mulacover_sample_section(config: RunConfig):
    section = config.mulacover
    if (config.trainer.backend != "mulacover" or section.conditioning_source != "midi"
            or section.conditioning_mode != "midi"):
        return section
    if section.melody_midi and section.chord_midi and section.lyrics.strip() and section.tags.strip():
        return section
    # The original training graph configures dataset columns rather than a
    # separate inference prompt. Reuse its validated, resolved first row.
    # Import only for this missing-conditioning path, after native training.
    from arrietty.training.mulacover import _read_training_rows

    row = _read_training_rows(config)[0]
    return replace(
        section,
        melody_midi=section.melody_midi or row.melody_midi,
        chord_midi=section.chord_midi or row.chord_midi,
        drum_midi=section.drum_midi or row.drum_midi,
        lyrics=section.lyrics if section.lyrics.strip() else row.lyrics,
        tags=section.tags if section.tags.strip() else row.tags,
    )


def build_post_train_sample_config(
    config: RunConfig,
    run_dir: Path,
    sample_dir: Path,
    *,
    adapter_path: Path | None = None,
) -> RunConfig:
    adapter = adapter_path or _adapter_path(config, run_dir)
    if adapter is None:
        raise ConfigError(f"No trained adapter was found for {config.trainer.backend} sampling.")
    if config.eval.prompt_suite is not None:
        # A suite owns all conditioning. Do not derive any of it from a training row.
        return replace(
            config, run_mode="generate",
            eval=replace(config.eval, adapter_path=adapter, audio_output=sample_dir,
                         evaluate_saved_checkpoints=False),
        )
    if config.trainer.backend == "lada_band":
        section = config.lada_band
        provenance = "configured vocal input"
        if section.vocal_path is None and section.vocal_tokens_path is None:
            from arrietty.training.lada_band_data import read_rows

            row = read_rows(config)[0]
            section = replace(section,
                              vocal_path=row["vocal_path"] if row["vocal_tokens_path"] is None else None,
                              vocal_tokens_path=row["vocal_tokens_path"],
                              text_embedding_path=section.text_embedding_path or row["text_embedding_path"],
                              reference_embedding_path=section.reference_embedding_path or row["reference_embedding_path"])
            provenance = "first training manifest row (training preview, not held-out evaluation)"
        return replace(config, run_mode="generate", lada_band=section,
                       eval=replace(config.eval, adapter_path=adapter, audio_output=sample_dir,
                                    prompt_id=provenance))
    style, lyrics, audio = _first_manifest_prompts(config)
    if config.trainer.backend == "songbloom":
        lyrics = config.eval.lyrics or "[intro] [inst] [outro]"
    elif config.trainer.backend == "yue" and (not lyrics.strip() or lyrics.strip().lower() in {"[instrumental]", "[inst]"}):
        lyrics = (
            "[verse]\nMoving through the electric night\nRhythm and light keep us alive\n"
            "[chorus]\nCarry the rhythm into the dawn\nElectric hearts keep moving on"
        )
    if config.trainer.backend == "yue":
        style = style.encode("ascii", errors="ignore").decode("ascii").strip() or "electronic instrumental"
        style = style[:64].rstrip(" ,.-")
    deepafx = config.deepafx_st
    midigpt_input = _first_manifest_midi(config) if config.trainer.backend == "midigpt" else None
    rift_svc = _rift_svc_sample_section(config, adapter) if config.trainer.backend == "rift_svc" else config.rift_svc
    songecho = config.songecho
    if config.trainer.backend == "songecho" and songecho.melody_path is None:
        # The training graph has no separate melody prompt. Use the same
        # validated first recording as training, for a training preview only.
        from arrietty.training.songecho_data import read_rows

        songecho = replace(songecho, melody_path=read_rows(config)[0]["audio"])
    if config.trainer.backend == "deepafx_st":
        source, reference = deepafx.source_wav_path, deepafx.reference_wav_path
        if not (source and reference and source.is_file() and reference.is_file() and source.resolve() != reference.resolve()):
            raise ConfigError("DeepAFx-ST post-train sampling needs two distinct configured local WAV paths.")
    reference_audio = config.eval.reference_audio
    if config.trainer.backend == "songbloom" and reference_audio is None and audio:
        # Preserve an explicit legacy file in style_prompt before using the manifest.
        try:
            has_legacy_audio = Path(config.eval.style_prompt).is_file()
        except (OSError, ValueError):
            has_legacy_audio = False
        if not has_legacy_audio:
            reference_audio = Path(audio)
    return replace(
        config,
        run_mode="generate",
        mulacover=_mulacover_sample_section(config),
        songecho=songecho,
        tria=replace(config.tria, adapter_path=adapter, output_wav=sample_dir / "tria.wav")
        if config.trainer.backend == "tria" else config.tria,
        midigpt=replace(config.midigpt, adapter_path=adapter, input_midi=midigpt_input,
                        output_midi=sample_dir / "midigpt.mid")
        if config.trainer.backend == "midigpt" else config.midigpt,
        deepafx_st=replace(deepafx, adapter_path=adapter, source_wav_path=source,
                           reference_wav_path=reference) if config.trainer.backend == "deepafx_st" else deepafx,
        rift_svc=rift_svc,
        eval=replace(
            config.eval,
            adapter_path=adapter,
            style_prompt=config.eval.style_prompt or style,
            reference_audio=reference_audio,
            lyrics=lyrics if config.trainer.backend == "songbloom" else (config.eval.lyrics or lyrics),
            duration_seconds=1.0 if config.trainer.backend == "songbloom" else min(config.eval.duration_seconds, 10.0),
            steps=1 if config.trainer.backend == "songbloom" else config.eval.steps,
            cfg_strength=1.5 if config.trainer.backend == "songbloom" else config.eval.cfg_strength,
            audio_output=sample_dir,
            evaluate_saved_checkpoints=False if config.trainer.backend == "ezaudio" else config.eval.evaluate_saved_checkpoints,
            seed=config.ezaudio.seed if config.trainer.backend == "ezaudio" else config.eval.seed,
        ),
    )
