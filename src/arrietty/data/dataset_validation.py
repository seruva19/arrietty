from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError


BACKEND_LABELS = {
    "acestep": "ACE-Step", "diffrhythm2": "DiffRhythm2", "songbloom": "SongBloom",
    "acemusic_flash": "ACE Music V1 Flash",
    "songgeneration": "SongGeneration", "stable_audio3": "Stable Audio 3", "stable_audio_open": "Stable Audio Open", "yue": "YuE",
    "heartlib": "HeartMuLa", "shao": "Shao", "funmusic": "FunMusic", "muse": "Muse", "musecontrollite": "MuseControlLite",
    "musicgen": "MusicGen", "songgen": "SongGen", "openmusic": "OpenMusic / QA-MDT", "mustango": "Mustango", "fluxmusic": "FluxMusic", "audioldm": "AudioLDM", "audioldm2": "AudioLDM2", "tango": "TANGO", "tango2": "TANGO 2", "jasco": "JASCO", "magnet": "MAGNeT", "musicgen_style": "MusicGen Style", "audiogen": "AudioGen", "diffrhythm": "DiffRhythm 1.2", "minimax_music3": "MiniMax Music 3", "versband": "VersBand", "notagen": "NotaGen", "musicldm": "MusicLDM", "yue2": "YuE2", "midi_llm": "MIDI-LLM", "mupt": "MuPT", "musemorphose": "MuseMorphose", "riffusion": "Riffusion", "pop2piano": "Pop2Piano", "anticipatory": "Anticipatory Music Transformer", "dance_diffusion": "Dance Diffusion", "spectrogram_diffusion": "Spectrogram Diffusion", "vampnet": "VampNet", "coconet": "Coconet", "seedvc": "Seed-VC", "textune": "Textune", "tunesformer": "TunesFormer", "themetransformer": "Theme Transformer", "melodyt5": "MelodyT5", "text2score": "Text2Score", "sonicmaster": "SonicMaster", "orpheus": "Orpheus Music Transformer", "giantmusic": "Giant Music Transformer", "chatmusician": "ChatMusician", "llambada": "Llambada", "songcomposer": "SongComposer", "songecho": "SongEcho", "tangoflux": "TangoFlux", "mlp_singer": "MLP Singer", "ddsp_svc": "DDSP-SVC", "composers_assistant": "Composer's Assistant 2", "stylesinger": "StyleSinger", "anyaccomp": "AnyAccomp", "lada_band": "LaDA-Band", "yingmusic_singer": "YingMusic-Singer-Plus", "yingmusic_singer_v1": "YingMusic-Singer", "ddsp_timbre": "DDSP Timbre Transfer", "midi_ddsp": "MIDI-DDSP", "ddsp_piano": "DDSP-Piano", "prompt_singer": "Prompt-Singer", "musecoco": "MuseCoco", "m2ugen": "M2UGen", "rave": "RAVE", "rift_svc": "RIFT-SVC", "hq_svc": "HQ-SVC", "samoye_svc": "SaMoye-SVC", "freesvc": "FreeSVC", "fish_diffusion": "Fish Diffusion", "rvc": "RVC", "nnsvs": "NNSVS", "musika": "Musika", "arranger": "Arranger", "musicvae": "MusicVAE", "ming_omni_tts": "Ming-omni-tts", "tcsinger": "TCSinger", "espnet_svs": "ESPnet SVS",
}
BACKEND_LABELS["magenta_rnn"] = "Magenta RNN"
BACKEND_LABELS["notochord"] = "Notochord"
BACKEND_LABELS["aria"] = "Aria"
BACKEND_LABELS["music_transformer"] = "Piano Transformer"
BACKEND_LABELS["lumina_t2music"] = "Lumina-T2Music"
BACKEND_LABELS.update({
    "gansynth": "GANSynth", "nsynth": "NSynth", "vidmuse": "VidMuse", "tria": "TRIA",
    "moonbeam": "Moonbeam", "midigpt": "MIDI-GPT", "ultimate_drums": "Ultimate Drums",
    "jukebox": "OpenAI Jukebox 1B Lyrics", "phraseldm": "PhraseLDM",
    "musicon_gen": "MusiConGen",
    "audiox": "AudioX", "ezaudio": "EzAudio", "musegran": "MuseGran", "mulacover": "MuLaCover",
    "music_flamingo": "Music Flamingo",
    "audio_flamingo_3": "Audio Flamingo 3",
    "qwen3_omni_30b": "Qwen3-Omni-30B Captioner",
    "laion_music_whisper": "Music Whisper",
    "sonicverse": "SonicVerse",
    "futga": "FUTGA",
    "blap": "BLAP",
    "lp_music_caps": "LP-MusicCaps",
    "musilingo": "MusiLingo",
    "songprep": "SongPrep",
    "songformer": "SongFormer",
    "tempo_rl_music": "TEMPO-RL Music",
    "acestep_captioner": "ACE-Step Captioner", "moss_music": "MOSS-Music", "mufun": "MuFun",
    "apollo": "Apollo", "audio_omni": "Audio-Omni", "basic_pitch": "Basic Pitch", "bs_roformer": "BS-RoFormer",
    "clamp3": "CLaMP 3", "clearervoice": "ClearerVoice MossFormer2", "controlfoley": "ControlFoley",
    "demucs": "Demucs", "deformer": "DeFormer", "flashsr": "FlashSR", "fluidsynth": "FluidSynth", "foleyworld": "FoleyWorld",
    "kimi_audio": "Kimi-Audio-7B", "mert_v2": "MERT-v2", "mimi": "Kyutai Mimi",
    "mimo_audio": "MiMo-Audio-7B", "moss_soundeffect_v2": "MOSS-SoundEffect v2.0",
    "mt3": "MT3", "muq": "MuQ", "muscriptor": "MuScriptor", "musicgen_stem": "MusicGen-Stem",
    "omniaudio_360": "OmniAudio 360V2SA", "open_qwen_music": "Open-Qwen-Music", "prismaudio": "PrismAudio",
    "sam_audio": "SAM Audio", "scnet": "SCNet", "sheetsage2": "SheetSage2", "stage": "STAGE",
    "step_audio_editx": "Step-Audio-EditX", "stable_audio_open_small": "Stable Audio Open Small", "text2midi": "Text2midi",
    "vevo_1_5": "Vevo 1.5", "xcodec2": "X-Codec 2", "yourmt3_plus": "YourMT3+",
})

CANONICAL_COLUMNS = {
    "id", "audio_path", "split", "caption", "lyrics", "lyrics_path", "tags", "genre",
    "language", "title", "artist", "duration_sec", "bpm", "key", "time_signature",
    "melody_audio_path", "vocal_audio_path", "abc_path", "period", "composer", "instrumentation",
    "midi_path", "beats_path", "license", "source_url", "consent",
    "semantic_tokens_path", "latents_path", "mel_path", "latent_path", "abc", "pitch",
    "video_path", "source_audio_path", "audio_condition_path", "audio_length", "rhythm_wav_path", "target_wav_path",
    "beat_path", "structure", "short_caption", "mood", "instruments", "vocals", "structure_json", "model_id",
    "audio_tokens_path", "melody_midi", "chord_midi", "drum_midi", "reference_audio",
}

REQUIREMENTS: dict[str, dict[str, Any]] = {
    "magenta_rt": {"special": "magenta_rt", "caption": True, "any": []},
    "acestep": {"any": [("caption", "tags", "title")]},
    "acemusic_flash": {"any": [("caption",)], "max_duration": 600.0},
    "diffrhythm2": {"special": "diffrhythm2"},
    "songbloom": {"any": [("lyrics", "lyrics_path", "caption")]},
    "songgeneration": {"any": [("lyrics", "lyrics_path", "caption")]},
    "stable_audio3": {"any": [("caption", "title")]},
    "stable_audio_open": {"any": [("caption", "title")], "max_duration": 47.0},
    "yue": {"any": [], "note": "Raw audio is split with Demucs and encoded with xcodec before training."},
    "heartlib": {"special": "heartlib"},
    "shao": {"any": [], "note": "Metadata is recommended; missing values fall back to a generic genre."},
    "funmusic": {"special": "funmusic_parquet", "splits": {"train", "validation"}},
    "muse": {"special": "muse_jsonl"},
    "musecontrollite": {"any": [("caption",), ("audio_path",)], "max_duration": 47.0},
    "versband": {"any": [("caption",), ("vocal_audio_path",)], "max_duration": 20.0},
    "notagen": {"special": "symbolic_abc"},
    "midi_llm": {"special": "configured_symbolic_midi"},
    "mupt": {"special": "symbolic_abc"},
    "musemorphose": {"special": "symbolic_remi"},
    "riffusion": {"audio": True, "caption": True},
    "pop2piano": {"audio": True, "special": "paired_midi"},
    "anticipatory": {"special": "configured_symbolic_midi"},
    "dance_diffusion": {"audio": True},
    "spectrogram_diffusion": {"audio": True, "special": "paired_midi"},
    "vampnet": {"audio": True},
    "coconet": {"special": "configured_symbolic_midi"},
    "seedvc": {"audio": True},
    "textune": {"caption": True, "special": "symbolic_abc"},
    "tunesformer": {"caption": False, "special": "symbolic_abc"},
    "themetransformer": {"caption": False, "special": "configured_symbolic_midi"},
    "melodyt5": {"caption": False, "special": "symbolic_abc"},
    "text2score": {"caption": False, "special": "symbolic_abc"},
    "sonicmaster": {"caption": True},
    "orpheus": {"caption": False, "special": "configured_symbolic_midi"},
    "giantmusic": {"caption": False, "special": "configured_symbolic_midi"},
    "chatmusician": {"caption": False, "special": "symbolic_abc"},
    # the accompaniment is the canonical audio_path; the vocal it accompanies is required per row
    "llambada": {"caption": False, "any": [("vocal_path",)]},
    # question/answer text rows; no audio - the answer is inline or in answer_path
    "songcomposer": {"caption": False, "special": "songcomposer_text"},
    # one recording and its caption per row; longer files are cropped to the 47.55 s window
    "songecho": {"any": [("caption",), ("audio_path",)]},
    # one recording and its caption per row; the first 30 s are used
    "tangoflux": {"any": [("caption",), ("audio_path",)]},
    "mmaudio": {"caption": False, "path_columns": ("video_path",)},
    "thinksound": {"caption": False, "path_columns": ("video_path",)},
    "prismaudio": {"caption": False, "path_columns": ("video_path",)},
    "hunyuanvideo_foley": {"caption": False, "path_columns": ("video_path",)},
    "foleyworld": {"caption": False, "path_columns": ("video_path",)},
    "controlfoley": {"caption": False, "path_columns": ("video_path",), "optional_path_columns": ("reference_audio",)},
    "omniaudio_360": {"caption": False, "path_columns": ("video_path",)},
    "so_vits_svc": {"caption": False, "path_columns": ("source_audio_path",)},
    "vevo_1_5": {"caption": False, "path_columns": ("source_audio_path",), "optional_path_columns": ("reference_audio",)},
    "step_audio_editx": {"caption": False, "path_columns": ("source_audio_path",)},
    "soulx_singer": {"caption": False, "optional_path_columns": ("midi_path", "source_audio_path", "reference_audio", "score_path", "reference_score")},
    "vocalrender": {"any": [("midi_path", "score_path")], "optional_path_columns": ("midi_path", "score_path", "reference_audio")},
    "humaneness_sv": {"any": [("lyrics",)], "optional_path_columns": ("midi_path", "reference_audio")},
    "acestep_captioner": {"special": "music_captioning"},
    "moss_music": {"special": "music_captioning"},
    "music_flamingo": {"special": "music_captioning"},
    "audio_flamingo_3": {"special": "music_captioning"},
    "qwen3_omni_30b": {"special": "music_captioning"},
    "laion_music_whisper": {"special": "music_captioning"},
    "sonicverse": {"special": "music_captioning"},
    "futga": {"special": "music_captioning"},
    "blap": {"special": "music_captioning"},
    "lp_music_caps": {"special": "music_captioning"},
    "musilingo": {"special": "music_captioning"},
    "songprep": {"special": "music_captioning"},
    "songformer": {"special": "music_captioning"},
    "tempo_rl_music": {"special": "music_captioning"},
    "mufun": {"special": "music_captioning"},
    "melodyflow": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "jam_0_5": {"any": [("caption",), ("lyrics",)]},
    "make_an_audio_2": {"any": [("caption",)]},
    "auffusion": {"any": [("caption",)]},
    "moss_soundeffect_v2": {"any": [("caption",)]},
    "mimo_audio": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "kimi_audio": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "audio_omni": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "open_qwen_music": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "musicgen_stem": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "stage": {"any": [("caption",)], "optional_path_columns": ("source_audio_path",)},
    "stable_audio_open_small": {"any": [("caption",)]},
    "mmt": {"target_column": "midi_path", "caption": False, "any": [("caption", "seed_midi_path")],
            "optional_path_columns": ("seed_midi_path",)},
    "text2midi": {"target_column": "midi_path", "caption": True, "any": [("caption",)]},
    "fluidsynth": {"caption": False, "optional_path_columns": ("midi_path",)},
    "basic_pitch": {"caption": False, "optional_path_columns": ("midi_path",)},
    "mt3": {"caption": False, "optional_path_columns": ("midi_path",)},
    "yourmt3_plus": {"caption": False, "optional_path_columns": ("midi_path",)},
    "muscriptor": {"caption": False, "optional_path_columns": ("midi_path",)},
    "sheetsage2": {"caption": False, "optional_path_columns": ("midi_path",)},
    "demucs": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "bs_roformer": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "scnet": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "deformer": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "apollo": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "clearervoice": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "flashsr": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "mimi": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "xcodec2": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "sam_audio": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "clamp3": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "mert_v2": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    "muq": {"caption": False, "optional_path_columns": ("source_audio_path",)},
    # MIDI, Korean lyrics and the sung recording per row; no caption
    "mlp_singer": {"caption": False, "any": [("audio_path",)]},
    # clean recordings of the target voice; no caption
    "ddsp_svc": {"caption": False, "any": [("audio_path",)]},
    "composers_assistant": {"caption": False, "special": "configured_symbolic_midi"},
    # annotated singing: the phone and note columns are checked when training reads the manifest
    "stylesinger": {"caption": False, "any": [("audio_path",)]},
    # stem pairs: both columns are checked when training reads the manifest
    "anyaccomp": {"caption": False, "any": [("vocal_path",), ("accompaniment_path",)]},
    "lada_band": {"caption": False, "special": "lada_band"},
    # solo singing with lyric lines and onsets: those columns are checked when training reads the manifest
    "yingmusic_singer": {"caption": False, "any": [("audio_path",)]},
    # solo singing with its lyrics: the lyrics column is checked when training reads the manifest
    "yingmusic_singer_v1": {"caption": False, "any": [("audio_path",)]},
    # monophonic recordings of one sound; pitch and loudness are extracted when training reads them
    "ddsp_timbre": {"caption": False, "any": [("audio_path",)]},
    # monophonic recordings with note-aligned MIDI; f0 and loudness are extracted when training reads them
    "midi_ddsp": {"caption": False, "any": [("audio_path",), ("midi_path",)]},
    # solo piano recordings with aligned MIDI; the pianoroll and 16-voice conditioning are built when training reads them
    "ddsp_piano": {"caption": False, "any": [("audio_path",), ("midi_path",)]},
    # Mandarin singing with phones, phone durations and gender: those columns are checked when training reads the manifest
    "prompt_singer": {"caption": False, "any": [("audio_path",)]},
    "musecoco": {"caption": False, "special": "configured_symbolic_midi"},
    # instruction and reply text per row, a music caption optional; no audio is read
    "m2ugen": {"caption": False, "special": "instruction_text"},
    "rave": {"caption": False, "any": [("audio_path",)]},
    "rift_svc": {"caption": False, "any": [("audio_path",)]},
    "hq_svc": {"caption": False, "any": [("audio_path",)]},
    "samoye_svc": {"caption": False, "any": [("audio_path",)]},
    "freesvc": {"caption": False, "any": [("audio_path",)]},
    "fish_diffusion": {"caption": False, "any": [("audio_path",)]},
    "rvc": {"caption": False, "any": [("audio_path",)]},
    "nnsvs": {"caption": False, "any": [("audio_path",)]},
    "magenta_rnn": {"caption": False, "special": "configured_symbolic_midi"},
    "notochord": {"caption": False, "special": "configured_symbolic_midi"},
    "aria": {"caption": False, "special": "configured_symbolic_midi"},
    "music_transformer": {"caption": False, "special": "configured_symbolic_midi"},
    "musika": {"caption": False, "any": [("audio_path",)]},
    "arranger": {"caption": False, "special": "configured_symbolic_midi"},
    "musicvae": {"caption": False, "special": "configured_symbolic_midi"},
    # music rows carry genre/mood/instrument/theme or a caption, sound rows a caption: checked when training reads the manifest
    "ming_omni_tts": {"caption": False, "any": [("audio_path",)]},
    "tcsinger": {"caption": False, "any": [("audio_path",)]},
    "espnet_svs": {"caption": False, "any": [("audio_path",)]},
    "musicldm": {"any": [("caption",)], "max_duration": 10.0},
    "musicgen": {"any": [("caption",)], "max_duration": 30.0},
    "yue2": {"special": "yue2"},
    "lumina_t2music": {"special": "lumina_t2music"},
    "gansynth": {"special": "pitched_audio"},
    "nsynth": {"special": "pitched_audio"},
    "vidmuse": {"special": "vidmuse"},
    "tria": {"special": "tria"},
    "moonbeam": {"special": "configured_symbolic_midi"},
    "midigpt": {"special": "configured_symbolic_midi"},
    "ultimate_drums": {"special": "configured_paired_midi"},
    "audiox": {"special": "audiox"},
    "ezaudio": {"special": "ezaudio"},
    "musegran": {"special": "musegran"},
    "mulacover": {"special": "mulacover"},
    "jukebox": {"special": "jukebox_cache"},
    "phraseldm": {"special": "phraseldm_latent"},
    "musicon_gen": {"special": "musicon_gen"},
    "songgen": {"any": [("caption", "lyrics")], "max_duration": 30.0},
    "openmusic": {"any": [("caption",)], "max_duration": 10.24},
    "mustango": {"any": [("caption",)], "max_duration": 10.0},
    "fluxmusic": {"any": [("caption",)], "max_duration": 10.0},
    **{name: {"any": [("caption",)], "max_duration": 10.0} for name in ("audioldm", "audioldm2", "tango", "tango2")},
    "jasco": {"any": [("caption",)], "max_duration": 10.0},
    **{name: {"any": [("caption",)], "max_duration": 30.0} for name in ("magnet", "musicgen_style")},
    "audiogen": {"any": [("caption",)], "max_duration": 10.0},
    "diffrhythm": {"any": [("lyrics", "lyrics_path"), ("caption", "tags")], "max_duration": 285.0},
    "minimax_music3": {"any": [("caption",)], "max_duration": 30.0},
}


def dataset_schema_capabilities() -> dict[str, dict[str, Any]]:
    """Return fresh F01 schema declarations for registered backends.

    Imports are lazy because F01 reads REQUIREMENTS here and the registry can
    reach configuration while importing backend modules.
    """
    from arrietty.backend_capabilities import capability_record
    from arrietty.model_backends.registry import iter_backend_modules

    backend_ids = sorted({str(module.BACKEND) for module in iter_backend_modules()})
    return {
        backend: capability_record(backend, "train", "canonical_dataset_schema")
        for backend in backend_ids
    }


def _issue(
    severity: str, code: str, message: str, suggestion: str, *, row: int | None = None,
    field: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"severity": severity, "code": code, "message": message, "suggestion": suggestion}
    if row is not None:
        result["row"] = row
    if field:
        result["field"] = field
    return result


def _has_any(row: dict[str, str], columns: tuple[str, ...]) -> bool:
    return any(str(row.get(column) or "").strip() for column in columns)


def _resolve_file(manifest: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else (manifest.parent / candidate).resolve()


def _validate_lada_band_pairs(
    manifest: Path, columns: set[str], rows: list[dict[str, str]], check_files: bool,
    config: Any,
) -> list[dict[str, Any]]:
    section = getattr(config, "lada_band", config)
    token_columns = (
        str(getattr(section, "vocal_tokens_column", "vocal_tokens_path") or "vocal_tokens_path"),
        str(getattr(section, "accompaniment_tokens_column", "accompaniment_tokens_path") or "accompaniment_tokens_path"),
    )
    audio_columns = (
        str(getattr(section, "vocal_column", "vocal_path") or "vocal_path"),
        str(getattr(section, "accompaniment_column", "accompaniment_path") or "accompaniment_path"),
    )
    audio_dir = getattr(getattr(config, "dataset", None), "audio_dir", None)
    issues: list[dict[str, Any]] = []
    missing_columns: set[str] = set()

    for index, row in enumerate(rows, start=2):
        token_values = [bool(str(row.get(column) or "").strip()) for column in token_columns]
        if token_values[0] != token_values[1]:
            missing = token_columns[0 if not token_values[0] else 1]
            issues.append(_issue(
                "error", "missing_value",
                f"LaDA-Band row {index} has an incomplete token pair; provide both token files or neither.",
                f"Populate {missing}, or clear both token fields to use the raw audio pair.",
                row=index, field=missing,
            ))
            continue

        selected_columns = token_columns if token_values[0] else audio_columns
        selected_kind = "token" if token_values[0] else "raw audio"
        for field in selected_columns:
            if field not in columns:
                if field not in missing_columns:
                    issues.append(_issue(
                        "error", "missing_column",
                        f"Required LaDA-Band {selected_kind} column '{field}' is missing.",
                        f"Add a {field} column to the manifest.", field=field,
                    ))
                    missing_columns.add(field)
                continue
            value = str(row.get(field) or "").strip()
            if not value:
                issues.append(_issue(
                    "error", "missing_value", f"LaDA-Band {selected_kind} path is empty.",
                    f"Populate {field} for the selected {selected_kind} pair.", row=index, field=field,
                ))
                continue
            if not check_files:
                continue
            try:
                from arrietty.data.manifest_paths import resolve_manifest_path

                resolved = resolve_manifest_path(
                    value, manifest.parent, audio_dir if selected_kind == "raw audio" else None,
                )
            except ConfigError as exc:
                issues.append(_issue(
                    "error", "missing_file", f"LaDA-Band {selected_kind} path cannot be resolved: {exc}",
                    "Use a manifest-relative path or set Dataset Source > Audio Dir Override.",
                    row=index, field=field,
                ))
                continue
            if not resolved.is_file():
                issues.append(_issue(
                    "error", "missing_file", f"LaDA-Band {selected_kind} file does not exist: {resolved}",
                    "Fix the path or restore the selected pair file.", row=index, field=field,
                ))
    return issues


def _validate_backend(
    backend: str, manifest: Path, columns: set[str], rows: list[dict[str, str]], check_files: bool,
    special_source: Path | None, config: Any = None,
) -> dict[str, Any]:
    requirement = REQUIREMENTS[backend]
    label = BACKEND_LABELS.get(backend, backend)
    issues: list[dict[str, Any]] = []
    special = requirement.get("special")
    if special == "magenta_rt":
        if "caption" not in columns:
            issues.append(_issue("error", "missing_column", "Caption column is missing.",
                                 "Add a caption column.", field="caption"))
        elif not any(str(row.get("caption") or "").strip() for row in rows):
            issues.append(_issue("error", "missing_value", "The manifest has no nonempty captions.",
                                 "Add at least one style caption.", field="caption"))
    elif special == "music_captioning":
        caption_field = str(getattr(getattr(config, "dataset", None), "caption_column", "caption") or "caption")
        variant = str(getattr(getattr(config, "trainer", None), "model_variant", "") or "")
        for field in ("id", "audio_path"):
            if field not in columns:
                issues.append(_issue(
                    "error", "missing_column", f"Required canonical column '{field}' is missing.",
                    f"Add a {field} column to the manifest.", field=field,
                ))
        for index, row in enumerate(rows, start=2):
            if "id" in columns and not str(row.get("id") or "").strip():
                issues.append(_issue("error", "missing_value", "Example id is empty.", "Assign a stable unique id.", row=index, field="id"))
            audio = str(row.get("audio_path") or "").strip()
            if "audio_path" in columns and not audio:
                issues.append(_issue("error", "missing_value", "audio_path is empty.", "Set audio_path to a local audio file.", row=index, field="audio_path"))
            elif audio and check_files and not _resolve_file(manifest, audio).is_file():
                issues.append(_issue("error", "missing_file", f"audio_path file does not exist: {audio}",
                                     "Fix the path or restore the file.", row=index, field="audio_path"))
            caption_fields = tuple(dict.fromkeys(("caption", caption_field)))
            has_caption = any(str(row.get(field) or "").strip() for field in caption_fields)
            has_lyrics = bool(str(row.get("lyrics") or "").strip())
            structure = str(row.get("structure_json") or "").strip()
            if variant == "acestep_transcriber" and not has_lyrics:
                issues.append(_issue(
                    "error", "missing_conditioning", "ACE-Step Transcriber training requires lyrics.",
                    "Populate lyrics for this row.", row=index, field="lyrics",
                ))
            elif backend in {"songprep", "songformer"}:
                if not structure and (backend == "songformer" or not has_lyrics):
                    issues.append(_issue(
                        "error", "missing_conditioning", "This annotator requires a structure or lyrics target."
                        if backend == "songprep" else "SongFormer requires timestamped sections.",
                        "Populate structure_json.", row=index, field="structure_json",
                    ))
            elif not has_caption and (not has_lyrics or backend == "musilingo"):
                joined = ", ".join((*caption_fields, "lyrics"))
                issues.append(_issue(
                    "error", "missing_conditioning", f"No caption or lyrics value in: {joined}.",
                    "Populate a caption or lyrics target.", row=index, field=caption_fields[-1],
                ))
            if structure:
                try:
                    json.loads(structure)
                except (TypeError, ValueError):
                    issues.append(_issue(
                        "error", "invalid_structure_json", "structure_json is not valid JSON.",
                        "Store the window/section structure as JSON.", row=index, field="structure_json",
                    ))
    elif special == "lada_band":
        issues.extend(_validate_lada_band_pairs(manifest, columns, rows, check_files, config))
    elif special == "audiox":
        section = getattr(config, "audiox", None)
        mappings = {
            "target": str(getattr(section, "target_audio_column", "audio_path")),
            "caption": str(getattr(section, "caption_column", "caption")),
            "video": str(getattr(section, "video_column", "video_path")),
            "audio_condition": str(getattr(section, "audio_condition_column", "audio_condition_path")),
        }
        for field in sorted(set(mappings.values()) - columns):
            issues.append(_issue(
                "error", "missing_column", f"Required AudioX column '{field}' is missing.",
                f"Add a {field} column to the manifest.", field=field,
            ))
        for index, row in enumerate(rows, start=2):
            target = str(row.get(mappings["target"]) or "").strip()
            if not target:
                issues.append(_issue(
                    "error", "missing_value", "AudioX target audio path is empty.",
                    f"Populate {mappings['target']}.", row=index, field=mappings["target"],
                ))
            elif check_files and not _resolve_file(manifest, target).is_file():
                issues.append(_issue(
                    "error", "missing_file", f"AudioX target audio file does not exist: {target}",
                    "Fix the path or restore the file.", row=index, field=mappings["target"],
                ))
            for key in ("video", "audio_condition"):
                if str(row.get(mappings[key]) or "").strip():
                    issues.append(_issue(
                        "error", "unsupported_conditioning",
                        "AudioX native training currently requires empty video and audio-conditioning cells.",
                        f"Clear {mappings[key]} for the currently supported text-only training path.",
                        row=index, field=mappings[key],
                    ))
    elif special == "ezaudio":
        section = getattr(config, "ezaudio", None)
        mappings = {
            "audio": str(getattr(section, "audio_column", "audio_path")),
            "caption": str(getattr(section, "caption_column", "caption")),
            "split": str(getattr(section, "split_column", "split")),
            "length": str(getattr(section, "audio_length_column", "audio_length")),
        }
        for field in sorted(set(mappings.values()) - columns):
            issues.append(_issue(
                "error", "missing_column", f"Required EzAudio column '{field}' is missing.",
                f"Add a {field} column to the manifest.", field=field,
            ))
        selected = 0
        for index, row in enumerate(rows, start=2):
            if str(row.get(mappings["split"]) or "") != "train":
                continue
            raw_length = str(row.get(mappings["length"]) or "")
            try:
                positive_length = float(raw_length) > 0
            except ValueError:
                issues.append(_issue(
                    "error", "invalid_audio_length",
                    f"EzAudio audio length is not numeric: {raw_length or '(empty)'}",
                    "Use a numeric duration in seconds.", row=index, field=mappings["length"],
                ))
                continue
            if not positive_length:
                continue
            selected += 1
            audio = str(row.get(mappings["audio"]) or "").strip()
            if not audio:
                issues.append(_issue(
                    "error", "missing_value", "EzAudio selected audio path is empty.",
                    f"Populate {mappings['audio']}.", row=index, field=mappings["audio"],
                ))
            elif check_files and not _resolve_file(manifest, audio).is_file():
                issues.append(_issue(
                    "error", "missing_file", f"EzAudio audio file does not exist: {audio}",
                    "Fix the path or restore the file.", row=index, field=mappings["audio"],
                ))
        if not selected:
            issues.append(_issue(
                "error", "empty_train_split", "EzAudio has no rows selected for training.",
                f"Add a row with {mappings['split']} exactly 'train' and positive {mappings['length']}.",
            ))
    elif special == "musegran":
        section = getattr(config, "musegran", None)
        mode = str(getattr(section, "data_mode", "audio"))
        source_field = str(getattr(
            section, "latent_column" if mode == "latent" else "audio_column",
            "latent_path" if mode == "latent" else "audio_path",
        ))
        bpm_field = str(getattr(section, "bpm_column", "bpm"))
        beat_field = str(getattr(section, "beat_path_column", "beat_path"))
        structure_field = str(getattr(section, "structure_column", "structure"))
        if mode not in {"audio", "latent"}:
            issues.append(_issue(
                "error", "invalid_data_mode", f"Invalid MuseGran data mode: {mode}.",
                "Choose audio or latent.",
            ))
        if source_field not in columns:
            issues.append(_issue(
                "error", "missing_column", f"Required MuseGran source column '{source_field}' is missing.",
                f"Add a {source_field} column for data_mode={mode}.", field=source_field,
            ))
        for index, row in enumerate(rows, start=2):
            source = str(row.get(source_field) or "").strip()
            if not source:
                issues.append(_issue(
                    "error", "missing_value", "MuseGran source path is empty.",
                    f"Populate {source_field}.", row=index, field=source_field,
                ))
            else:
                source_path = _resolve_file(manifest, source)
                if mode == "latent" and source_path.suffix.lower() != ".npy":
                    issues.append(_issue(
                        "error", "invalid_latent_format", "MuseGran latent input must be a .npy file.",
                        "Store the latent as a non-pickle NumPy .npy array.", row=index, field=source_field,
                    ))
                elif check_files and not source_path.is_file():
                    issues.append(_issue(
                        "error", "missing_file", f"MuseGran source file does not exist: {source}",
                        "Fix the path or restore the file.", row=index, field=source_field,
                    ))
                elif check_files and mode == "latent":
                    import numpy as np

                    try:
                        latent = np.load(source_path, allow_pickle=False, mmap_mode="r")
                        if not isinstance(latent, np.ndarray):
                            latent.close()
                            raise ValueError("expected a single .npy array")
                    except (EOFError, OSError, ValueError) as exc:
                        issues.append(_issue(
                            "error", "invalid_latent", f"MuseGran latent cannot be loaded safely: {exc}",
                            "Write a valid non-pickle NumPy array.", row=index, field=source_field,
                        ))
                    else:
                        if latent.ndim != 2:
                            issues.append(_issue(
                                "error", "invalid_latent_shape",
                                f"MuseGran latent must be rank 2, got shape {latent.shape}.",
                                "Store a [channels, frames] array.", row=index, field=source_field,
                            ))
                        try:
                            finite = bool(np.isfinite(latent).all())
                        except TypeError:
                            finite = False
                        if not finite:
                            issues.append(_issue(
                                "error", "non_finite_latent", "MuseGran latent contains non-finite values.",
                                "Replace NaN or infinite values.", row=index, field=source_field,
                            ))
            raw_bpm = str(row.get(bpm_field) or "").strip()
            if raw_bpm:
                try:
                    float(raw_bpm)
                except ValueError:
                    issues.append(_issue(
                        "error", "invalid_bpm", f"MuseGran BPM is not numeric: {raw_bpm}",
                        "Use a numeric BPM or leave the cell blank for the configured fallback.",
                        row=index, field=bpm_field,
                    ))
            beat_value = str(row.get(beat_field) or "").strip() if beat_field else ""
            if beat_value:
                beat_path = _resolve_file(manifest, beat_value)
                if beat_path.suffix.lower() != ".npy":
                    issues.append(_issue(
                        "error", "invalid_beat_format", "MuseGran beat_path must be a .npy file.",
                        "Store beats as a non-pickle NumPy .npy array.", row=index, field=beat_field,
                    ))
                elif check_files and not beat_path.is_file():
                    issues.append(_issue(
                        "error", "missing_file", f"MuseGran beat file does not exist: {beat_value}",
                        "Fix the path or restore the file.", row=index, field=beat_field,
                    ))
                elif check_files:
                    import numpy as np

                    try:
                        beats = np.load(beat_path, allow_pickle=False)
                        valid_beats = beats.ndim == 2 and beats.shape[1] >= 2 and bool(np.isfinite(beats).all())
                    except (EOFError, OSError, TypeError, ValueError):
                        valid_beats = False
                    if not valid_beats:
                        issues.append(_issue(
                            "error", "invalid_beats", "MuseGran beat array must contain finite [time, downbeat] rows.",
                            "Write a finite rank-2 array with at least two columns.", row=index, field=beat_field,
                        ))
            structure_value = str(row.get(structure_field) or "").strip() if structure_field else ""
            if structure_value:
                try:
                    json.loads(structure_value)
                except json.JSONDecodeError:
                    issues.append(_issue(
                        "error", "invalid_structure", "MuseGran structure is not valid inline JSON.",
                        "Use valid inline JSON or leave the cell blank for the configured fallback.",
                        row=index, field=structure_field,
                    ))
        if mode == "latent":
            issues.append(_issue(
                "info", "latent_channels_unchecked",
                "MuseGran latent channel count is not checked by the lightweight preflight.",
                "The native trainer verifies the first dimension against model.io_channels after loading weights.",
            ))
    elif special == "diffrhythm2":
        from arrietty.diffrhythm2_inputs import resolve_row_conditioning

        for index, row in enumerate(rows, start=2):
            if (row.get("split") or "train").strip() != "train":
                continue
            try:
                resolve_row_conditioning(
                    row, getattr(config, "diffrhythm2", None), manifest.parent, check_files=check_files,
                )
            except ConfigError as exc:
                issues.append(_issue(
                    "error", "invalid_conditioning", str(exc),
                    "Provide valid lyrics and a style description or reference audio.", row=index,
                ))
    elif special == "heartlib":
        section = getattr(config, "heartlib", None)
        token_source = str(getattr(section, "token_source", "official_encoder"))
        token_column = str(getattr(section, "token_column", "heartcodec_tokens"))
        tags_column = str(getattr(section, "tags_column", "tags"))
        lyrics_column = str(getattr(section, "lyrics_column", "lyrics"))
        required = {"id", tags_column, lyrics_column}
        required.add(token_column if token_source == "exact" else "audio_path")
        for field in sorted(required - columns):
            issues.append(_issue(
                "error", "missing_column", f"Required HeartMuLa column '{field}' is missing.",
                f"Add a {field} column to the manifest.", field=field,
            ))
        for index, row in enumerate(rows, start=2):
            for field in required:
                value = str(row.get(field) or "").strip()
                if field in columns and not value:
                    issues.append(_issue(
                        "error", "missing_value", f"HeartMuLa {field} is empty.",
                        f"Populate {field} for this row.", row=index, field=field,
                    ))
                elif field == "audio_path" and value and check_files and not _resolve_file(manifest, value).is_file():
                    issues.append(_issue(
                        "error", "missing_file", f"HeartMuLa audio file does not exist: {value}",
                        "Fix audio_path or restore the file.", row=index, field=field,
                    ))
                elif field == token_column and value and not value.lstrip().startswith("[") and check_files:
                    if not _resolve_file(manifest, value).is_file():
                        issues.append(_issue(
                            "error", "missing_file", f"HeartMuLa token file does not exist: {value}",
                            f"Fix {token_column} or restore the file.", row=index, field=field,
                        ))
        if token_source == "bridge_experimental":
            if check_files and getattr(getattr(config, "trainer", None), "checkpoints_dir", None) is not None:
                from arrietty.assets.heartlib import heartlib_bridge_path

                bridge_path = heartlib_bridge_path(config)
                if not bridge_path.is_file():
                    issues.append(_issue(
                        "error", "missing_bridge_checkpoint",
                        f"HeartMuLa bridge_experimental requires a compatible bridge checkpoint: {bridge_path}",
                        "Set heartlib.bridge_path to the local bridge checkpoint.",
                    ))
            issues.append(_issue(
                "warning", "approximate_encoder", "HeartMuLa is configured to use the experimental audio-token bridge.",
                "Use official_encoder for released HeartCodec targets.",
            ))
    elif special == "mulacover":
        section = getattr(config, "mulacover", None)
        token_source = str(getattr(section, "token_source", "exact"))
        conditioning_source = str(getattr(section, "conditioning_source", "midi"))
        mappings = {
            "audio": str(getattr(section, "audio_column", "audio_path")),
            "tokens": str(getattr(section, "audio_tokens_column", "audio_tokens_path")),
            "lyrics": str(getattr(section, "lyrics_column", "lyrics")),
            "tags": str(getattr(section, "tags_column", "tags")),
            "melody": str(getattr(section, "melody_midi_column", "melody_midi")),
            "chord": str(getattr(section, "chord_midi_column", "chord_midi")),
            "drums": str(getattr(section, "drum_midi_column", "")),
            "reference": str(getattr(section, "reference_audio_column", "reference_audio")),
        }
        if token_source not in {"exact", "heartcodec_encoder"}:
            issues.append(_issue(
                "error", "invalid_token_source", f"Invalid MuLaCover token source: {token_source}.",
                "Choose exact or heartcodec_encoder.",
            ))
        if conditioning_source not in {"midi", "reference_audio"}:
            issues.append(_issue(
                "error", "invalid_conditioning_source",
                f"Invalid MuLaCover conditioning source: {conditioning_source}.",
                "Choose midi or reference_audio.",
            ))
        required = {mappings["lyrics"], mappings["tags"]}
        required.add(mappings["tokens"] if token_source == "exact" else mappings["audio"])
        if conditioning_source == "midi":
            required.update((mappings["melody"], mappings["chord"]))
            if mappings["drums"]:
                required.add(mappings["drums"])
        else:
            required.add(mappings["reference"])
        for field in sorted(required - columns):
            issues.append(_issue(
                "error", "missing_column", f"Required MuLaCover column '{field}' is missing.",
                f"Add a {field} column to the manifest.", field=field,
            ))
        complete_rows = 0
        exact_shallow_only = False
        for index, row in enumerate(rows, start=2):
            if str(row.get("split") or "train").strip() != "train":
                continue
            values = {key: str(row.get(field) or "").strip() for key, field in mappings.items() if field}
            completeness = [values.get("lyrics", ""), values.get("tags", "")]
            completeness.append(values.get("tokens", "") if token_source == "exact" else values.get("audio", ""))
            if conditioning_source == "midi":
                completeness.extend((values.get("melody", ""), values.get("chord", "")))
            else:
                completeness.append(values.get("reference", ""))
            if not all(completeness):
                issues.append(_issue(
                    "warning", "skipped_incomplete_row",
                    "MuLaCover native training skips this incomplete train row.",
                    "Populate lyrics, tags, the selected target, and selected conditioning fields.", row=index,
                ))
                continue
            complete_rows += 1
            path_keys = ["audio"] if token_source == "heartcodec_encoder" else []
            if conditioning_source == "midi":
                path_keys.extend(("melody", "chord"))
                if values.get("drums"):
                    path_keys.append("drums")
            else:
                path_keys.append("reference")
            if check_files:
                for key in path_keys:
                    value = values[key]
                    if not _resolve_file(manifest, value).is_file():
                        issues.append(_issue(
                            "error", "missing_file", f"MuLaCover {key} file does not exist: {value}",
                            "Fix the path or restore the file.", row=index, field=mappings[key],
                        ))
            if token_source == "exact":
                token_value = values["tokens"]
                if token_value.startswith("["):
                    try:
                        import numpy as np

                        tokens = np.asarray(json.loads(token_value))
                    except (json.JSONDecodeError, ValueError):
                        issues.append(_issue(
                            "error", "invalid_tokens", "MuLaCover inline tokens are not valid JSON.",
                            "Use a rectangular JSON array of frames and codebooks.", row=index, field=mappings["tokens"],
                        ))
                    else:
                        if tokens.ndim != 2 or tokens.shape[0] < 2:
                            issues.append(_issue(
                                "error", "invalid_token_shape",
                                f"MuLaCover tokens must be rank 2 with at least two frames, got {tokens.shape}.",
                                "Use a [frames, codebooks] JSON array.", row=index, field=mappings["tokens"],
                            ))
                else:
                    token_path = _resolve_file(manifest, token_value)
                    suffix = token_path.suffix.lower()
                    if suffix not in {".npy", ".pt", ".pth", ".safetensors", ".json"}:
                        issues.append(_issue(
                            "error", "unsupported_token_format",
                            f"Unsupported MuLaCover token format: {suffix or '(none)'}.",
                            "Use .npy, .pt, .pth, .safetensors, or .json.", row=index, field=mappings["tokens"],
                        ))
                    elif check_files and not token_path.is_file():
                        issues.append(_issue(
                            "error", "missing_file", f"MuLaCover token file does not exist: {token_value}",
                            "Fix the path or restore the file.", row=index, field=mappings["tokens"],
                        ))
                    elif check_files and suffix in {".npy", ".json"}:
                        import numpy as np

                        try:
                            tokens = (np.load(token_path, allow_pickle=False, mmap_mode="r") if suffix == ".npy" else
                                      np.asarray(json.loads(token_path.read_text(encoding="utf-8"))))
                            if not isinstance(tokens, np.ndarray):
                                tokens.close()
                                raise ValueError("expected a single .npy array")
                        except (EOFError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                            issues.append(_issue(
                                "error", "invalid_tokens", f"MuLaCover tokens cannot be loaded safely: {exc}",
                                "Write a valid non-pickle rank-2 token array.", row=index, field=mappings["tokens"],
                            ))
                        else:
                            if tokens.ndim != 2 or tokens.shape[0] < 2:
                                issues.append(_issue(
                                    "error", "invalid_token_shape",
                                    f"MuLaCover tokens must be rank 2 with at least two frames, got {tokens.shape}.",
                                    "Use a [frames, codebooks] token array.", row=index, field=mappings["tokens"],
                                ))
                    elif suffix in {".pt", ".pth", ".safetensors"}:
                        exact_shallow_only = True
        if not complete_rows:
            issues.append(_issue(
                "error", "empty_train_split", "MuLaCover has no complete train rows.",
                "Add a complete row in the train split for the configured token and conditioning sources.",
            ))
        if token_source == "heartcodec_encoder":
            issues.append(_issue(
                "info", "heartcodec_unchecked",
                "Target audio is not decoded or tokenized by the lightweight MuLaCover preflight.",
                "The native trainer validates decoding and HeartCodec tokenization when model assets are loaded.",
            ))
        elif exact_shallow_only:
            issues.append(_issue(
                "info", "token_payload_unchecked",
                "Binary MuLaCover token payload contents are not inspected by the lightweight preflight.",
                "The native safe token loader validates tensor keys, shape, codebook count, integrality, and range.",
            ))
        elif token_source == "exact" and complete_rows:
            issues.append(_issue(
                "info", "token_semantics_unchecked",
                "MuLaCover token codebook count, integrality, and value range are not checked by this preflight.",
                "The native safe token loader performs full model-aware token validation.",
            ))
    elif special == "yue2":
        section = getattr(config, "yue2", None)
        objective, cot = str(getattr(section, "objective", "acoustic")), str(getattr(section, "cot", "off"))
        encoder = str(getattr(section, "semantic_encoder", "none") or "none")
        mappings = {key: str(getattr(section, f"{key}_column", default)) for key, default in {
            "caption": "caption", "audio": "audio_path", "semantic_tokens": "semantic_tokens_path",
            "latents": "latents_path", "abc": "abc",
        }.items()}
        if objective not in {"acoustic", "semantic", "joint", "paired"}:
            issues.append(_issue("error", "invalid_objective", f"Invalid YuE2 objective: {objective}.", "Choose acoustic, semantic, joint, or paired."))
        if cot not in {"off", "melody", "full"}:
            issues.append(_issue("error", "invalid_cot", f"Invalid YuE2 CoT mode: {cot}.", "Choose off, melody, or full."))
        required = {mappings["caption"]}
        if objective in {"semantic", "joint", "paired"} and encoder == "none": required.add(mappings["semantic_tokens"])
        if cot in {"melody", "full"}: required.add(mappings["abc"])
        for field in sorted(required - columns):
            issues.append(_issue("error", "missing_column", f"Required YuE2 column '{field}' is missing.", f"Add a {field} column to the manifest.", field=field))
        if objective in {"semantic", "joint", "paired"} and encoder != "none" and not ({mappings["semantic_tokens"], mappings["audio"]} & columns):
            issues.append(_issue("error", "missing_column", "YuE2 semantic training needs a token column or audio for the semantic encoder.", f"Add {mappings['semantic_tokens']} or {mappings['audio']}.", field=mappings["audio"]))
        if objective in {"acoustic", "joint", "paired"} and not ({mappings["audio"], mappings["latents"]} & columns):
            issues.append(_issue("error", "missing_column", "YuE2 requires an audio or latent column.", f"Add {mappings['audio']} or {mappings['latents']}.", field=mappings["audio"]))
        for index, row in enumerate(rows, start=2):
            values = {key: str(row.get(column) or "").strip() for key, column in mappings.items()}
            if not values["caption"]:
                issues.append(_issue("error", "missing_conditioning", "YuE2 caption is empty.", f"Populate {mappings['caption']}.", row=index, field=mappings["caption"]))
            if objective in {"semantic", "joint", "paired"} and not values["semantic_tokens"] and not (encoder != "none" and values["audio"]):
                issues.append(_issue("error", "missing_value", "YuE2 semantic tokens are required for this objective.", "Provide precomputed semantic tokens, or audio with yue2.semantic_encoder set (approximate community tokens).", row=index, field=mappings["semantic_tokens"]))
            if objective in {"acoustic", "joint", "paired"} and not (values["audio"] or values["latents"]):
                issues.append(_issue("error", "missing_value", "YuE2 acoustic training requires audio or VAE latents.", "Provide audio, or precompute aligned [T,64] VAE latents.", row=index, field=mappings["audio"]))
            if cot in {"melody", "full"} and not values["abc"]:
                issues.append(_issue("error", "missing_value", f"YuE2 cot={cot} requires ABC.", f"Populate {mappings['abc']} with ABC text.", row=index, field=mappings["abc"]))
            if check_files:
                for key in ("audio", "semantic_tokens", "latents"):
                    value = values[key]
                    if value and not _resolve_file(manifest, value).is_file():
                        issues.append(_issue("error", "missing_file", f"YuE2 {key} file does not exist: {value}", "Fix the path or restore the file.", row=index, field=mappings[key]))
    elif special == "lumina_t2music":
        section = getattr(config, "lumina_t2music", None)
        caption_field = getattr(section, "caption_column", "caption")
        source_fields = tuple(getattr(section, key, default) for key, default in (
            ("audio_column", "audio_path"), ("mel_column", "mel_path"), ("latent_column", "latent_path")
        ))
        mode = getattr(section, "data_mode", "audio")
        selected_field = dict(zip(("audio", "mel", "latent"), source_fields)).get(mode, source_fields[0])
        if caption_field not in columns:
            issues.append(_issue("error", "missing_column", "Required Lumina caption column is missing.", f"Add a {caption_field} column.", field=caption_field))
        if selected_field not in columns:
            issues.append(_issue("error", "missing_column", "Lumina source column for the configured data mode is missing.", f"Add {selected_field} for data_mode={mode}.", field=selected_field))
        for index, row in enumerate(rows, start=2):
            if not str(row.get(caption_field) or "").strip():
                issues.append(_issue("error", "missing_value", "Lumina caption is empty.", "Write a music caption.", row=index, field=caption_field))
            sources = [(field, str(row.get(field) or "").strip()) for field in source_fields if str(row.get(field) or "").strip()]
            if len(sources) != 1 or (sources and sources[0][0] != selected_field):
                issues.append(_issue("error", "invalid_source", "Lumina requires exactly the source selected by data_mode per row.", f"Set only {selected_field} for data_mode={mode}.", row=index, field=selected_field))
            elif check_files and not _resolve_file(manifest, sources[0][1]).is_file():
                issues.append(_issue("error", "missing_file", f"Lumina source file does not exist: {sources[0][1]}", "Fix the path or restore the file.", row=index, field=sources[0][0]))
    elif special == "pitched_audio":
        section = getattr(config, backend, None)
        audio_field = str(getattr(section, "audio_column", "audio_path"))
        pitch_field = str(getattr(section, "pitch_column", "pitch"))
        pitch_min, pitch_max = (24, 84) if backend == "gansynth" else (0, 127)
        for field in (audio_field, pitch_field):
            if field not in columns:
                issues.append(_issue("error", "missing_column", f"Required {label} column '{field}' is missing.", f"Add a {field} column.", field=field))
        for index, row in enumerate(rows, start=2):
            audio = str(row.get(audio_field) or "").strip()
            if not audio:
                issues.append(_issue("error", "missing_value", f"{label} audio path is empty.", f"Populate {audio_field}.", row=index, field=audio_field))
            elif check_files and not _resolve_file(manifest, audio).is_file():
                issues.append(_issue("error", "missing_file", f"{label} audio file does not exist: {audio}", "Fix the path or restore the file.", row=index, field=audio_field))
            raw_pitch = str(row.get(pitch_field) or "").strip()
            try:
                pitch = int(raw_pitch)
            except ValueError:
                issues.append(_issue("error", "invalid_pitch", f"{label} pitch is not an integer: {raw_pitch or '(empty)'}", f"Use an integer from {pitch_min} to {pitch_max}.", row=index, field=pitch_field))
            else:
                if not pitch_min <= pitch <= pitch_max:
                    issues.append(_issue("error", "invalid_pitch", f"{label} pitch {pitch} is outside {pitch_min}..{pitch_max}.", f"Use an integer from {pitch_min} to {pitch_max}.", row=index, field=pitch_field))
    elif special in {"vidmuse", "tria"}:
        section = getattr(config, backend, None)
        fields = (("audio_path", str(getattr(section, "video_column", "video_path"))) if backend == "vidmuse" else
                  (str(getattr(section, "rhythm_column", "rhythm_wav_path")), str(getattr(section, "target_column", "target_wav_path"))))
        for field in fields:
            if field not in columns:
                issues.append(_issue("error", "missing_column", f"Required {label} column '{field}' is missing.", f"Add a {field} column.", field=field))
        for index, row in enumerate(rows, start=2):
            for field in fields:
                value = str(row.get(field) or "").strip()
                if not value:
                    issues.append(_issue("error", "missing_value", f"{label} path '{field}' is empty.", f"Populate {field}.", row=index, field=field))
                elif check_files and not _resolve_file(manifest, value).is_file():
                    issues.append(_issue("error", "missing_file", f"{label} file does not exist: {value}", "Fix the path or restore the file.", row=index, field=field))
    elif special == "symbolic_abc":
        for field in ("id", "abc_path"):
            if field not in columns:
                issues.append(_issue("error", "missing_column", f"Required symbolic column '{field}' is missing.", f"Add a {field} column to the manifest.", field=field))
        for index, row in enumerate(rows, start=2):
            abc = str(row.get("abc_path") or "").strip()
            if not abc:
                issues.append(_issue("error", "missing_value", "ABC path is empty.", "Set abc_path to a score file.", row=index, field="abc_path"))
            elif check_files and not _resolve_file(manifest, abc).is_file():
                issues.append(_issue("error", "missing_file", f"ABC score does not exist: {abc}", "Fix abc_path or restore the score.", row=index, field="abc_path"))
    elif special in {"configured_symbolic_midi", "configured_paired_midi"}:
        section = getattr(config, backend, None)
        midi_attribute = "midi_path_column" if backend == "midi_llm" else "midi_column"
        fields = [str(getattr(section, midi_attribute, "midi_path"))]
        if special == "configured_paired_midi":
            fields.append(str(getattr(section, "condition_midi_column", "condition_midi_path")))
        for field in fields:
            if field not in columns:
                issues.append(_issue(
                    "error", "missing_column",
                    f"Required {label} MIDI column '{field}' is missing.",
                    f"Add a {field} column to the manifest.", field=field,
                ))
        for index, row in enumerate(rows, start=2):
            for field in fields:
                value = str(row.get(field) or "").strip()
                if not value:
                    issues.append(_issue(
                        "error", "missing_value",
                        f"{label} MIDI path '{field}' is empty.",
                        f"Populate {field}.", row=index, field=field,
                    ))
                elif check_files and not _resolve_file(manifest, value).is_file():
                    issues.append(_issue(
                        "error", "missing_file",
                        f"{label} MIDI file does not exist: {value}",
                        "Fix the path or restore the file.", row=index, field=field,
                    ))
    elif special == "jukebox_cache":
        section = getattr(config, "jukebox", None)
        field = str(getattr(section, "cache_column", "jukebox_cache") or "jukebox_cache")
        if field not in columns:
            issues.append(_issue(
                "error", "missing_column", f"Required Jukebox cache column '{field}' is missing.",
                f"Add a {field} column to the manifest.", field=field,
            ))
        retained = []
        for index, row in enumerate(rows, start=2):
            value = str(row.get(field, "") or "").strip()
            if value:
                retained.append((index, value))
        if not retained:
            issues.append(_issue(
                "error", "missing_value", f"Jukebox manifest has no '{field}' cache entries.",
                f"Populate {field} in at least one row.", field=field,
            ))
        elif check_files:
            for index, value in retained:
                if not _resolve_file(manifest, value).is_file():
                    issues.append(_issue(
                        "error", "missing_file", f"Jukebox cache file does not exist: {value}",
                        "Fix the path or restore the cache file.", row=index, field=field,
                    ))
    elif special == "phraseldm_latent":
        import numpy as np

        section = getattr(config, "phraseldm", None)
        latent_field = str(getattr(section, "latent_column", "latent_path"))
        midi_field = str(getattr(section, "midi_column", "midi_path"))
        for field in (latent_field, midi_field):
            if field not in columns:
                issues.append(_issue(
                    "error", "missing_column", f"Required PhraseLDM column '{field}' is missing.",
                    f"Add a {field} column to the manifest.", field=field,
                ))
        # Native PhraseLDM applies the MIDI-wide gates if any raw MIDI cell is truthy,
        # even before it rejects a row that also contains a latent path.
        has_midi = any(row.get(midi_field) for row in rows)
        for index, row in enumerate(rows, start=2):
            # Deliberately use raw truthiness: this matches PhraseLDM's native loader.
            latent = row.get(latent_field, "") or ""
            midi = row.get(midi_field, "") or ""
            if bool(latent) == bool(midi):
                issues.append(_issue(
                    "error", "invalid_source", "PhraseLDM requires exactly one latent or MIDI path per row.",
                    f"Populate exactly one of {latent_field} and {midi_field}.", row=index, field=latent_field,
                ))
                continue
            value = str(latent or midi)
            path = _resolve_file(manifest, value)
            field = latent_field if latent else midi_field
            if latent and path.suffix != ".npy":
                issues.append(_issue(
                    "error", "invalid_format", "PhraseLDM latent input must use the .npy suffix.",
                    "Save the phrase latents as a NumPy .npy array.", row=index, field=field,
                ))
                continue
            if midi:
                if path.suffix.lower() not in {".mid", ".midi"}:
                    issues.append(_issue(
                        "error", "invalid_format", "PhraseLDM MIDI input must use .mid or .midi.",
                        "Provide a Standard MIDI File.", row=index, field=field,
                    ))
                    continue
            if check_files and not path.is_file():
                issues.append(_issue(
                    "error", "missing_file", f"PhraseLDM input file does not exist: {value}",
                    "Fix the path or restore the input file.", row=index, field=field,
                ))
                continue
            if latent and check_files:
                try:
                    array = np.load(path, allow_pickle=False, mmap_mode="r")
                    if not isinstance(array, np.ndarray):
                        array.close()
                        raise ValueError("expected a single .npy array")
                    valid = (
                        np.issubdtype(array.dtype, np.number)
                        and array.ndim == 2 and array.shape[1] == 64
                        and 1 <= array.shape[0] <= 512 and bool(np.isfinite(array).all())
                    )
                except (OSError, TypeError, ValueError):
                    valid = False
                if not valid:
                    issues.append(_issue(
                        "error", "invalid_latent", f"Invalid PhraseLDM latent array: {value}",
                        "Use a finite numeric NumPy array shaped [1..512, 64].", row=index, field=field,
                    ))
        if has_midi:
            if not bool(getattr(section, "midi_key_normalized", False)):
                issues.append(_issue(
                    "error", "midi_not_normalized",
                    "PhraseLDM MIDI rows require midi_key_normalized=true (C major/A minor).",
                    "Normalize the phrase MIDI and set phraseldm.midi_key_normalized to true.", field=midi_field,
                ))
            for key in ("vae_dir", "tokenizer_dir"):
                value = getattr(section, key, None)
                if value is None:
                    issues.append(_issue(
                        "error", "missing_config", f"PhraseLDM MIDI preprocessing requires phraseldm.{key}.",
                        f"Configure the local PhraseLDM {key} directory.", field=key,
                    ))
                elif check_files and not Path(value).is_dir():
                    issues.append(_issue(
                        "error", "missing_file", f"PhraseLDM {key} directory does not exist: {value}",
                        f"Fix phraseldm.{key} or restore the directory.", field=key,
                    ))
    elif special == "musicon_gen":
        from arrietty.musicon_chords import chord_pitch_indices

        section = getattr(config, "musicon_gen", None)
        fields = {
            "audio": "audio_path",
            "caption": str(getattr(section, "caption_column", "caption") or "caption"),
            "chords": str(getattr(section, "chord_column", "chords") or "chords"),
            "chord_path": str(getattr(section, "chord_path_column", "chord_path") or "chord_path"),
            "beat_path": str(getattr(section, "beat_path_column", "beats_path") or "beats_path"),
            "bpm": str(getattr(section, "bpm_column", "bpm") or "bpm"),
            "meter": str(getattr(section, "meter_column", "meter") or "meter"),
        }
        for field in (fields["audio"], fields["caption"]):
            if field not in columns:
                issues.append(_issue(
                    "error", "missing_column", f"Required MusiConGen column '{field}' is missing.",
                    f"Add a {field} column to the manifest.", field=field,
                ))
        if not ({fields["chords"], fields["chord_path"]} & columns):
            issues.append(_issue(
                "error", "missing_column", "MusiConGen needs an inline chord or chord-path column.",
                f"Add {fields['chords']} or {fields['chord_path']} to the manifest.", field=fields["chords"],
            ))
        usable = []
        for index, row in enumerate(rows, start=2):
            # Preserve native truthiness filtering: unusable rows are skipped, not diagnosed.
            if not row.get(fields["audio"]) or not row.get(fields["caption"]):
                continue
            if not (row.get(fields["chords"]) or row.get(fields["chord_path"])):
                continue
            usable.append((index, row))
        if not usable:
            issues.append(_issue(
                "error", "missing_value", "MusiConGen manifest has no rows with audio, caption, and chord controls.",
                "Populate audio, caption, and inline chords or a chord path in at least one row.",
            ))
        for index, row in usable:
            for key in ("audio", "chord_path", "beat_path"):
                value = str(row.get(fields[key], "") or "").strip()
                if key == "audio" and not value:
                    issues.append(_issue(
                        "error", "missing_value", "MusiConGen audio path is empty.",
                        f"Populate {fields[key]} with a local audio path.", row=index, field=fields[key],
                    ))
                elif value and check_files and not _resolve_file(manifest, value).is_file():
                    issues.append(_issue(
                        "error", "missing_file", f"MusiConGen {key.replace('_', ' ')} file does not exist: {value}",
                        "Fix the path or restore the file.", row=index, field=fields[key],
                    ))
            numbers = (("bpm", 120.0, False), ("meter", 4.0, True))
            for key, default, integer in numbers:
                raw = str(row.get(fields[key], "") or "").strip()
                try:
                    number = float(raw) if raw else default
                    converted = int(number) if integer else number
                    valid = math.isfinite(number) and converted > 0
                except (OverflowError, ValueError):
                    valid = False
                if not valid:
                    issues.append(_issue(
                        "error", "invalid_number", f"MusiConGen {key} must be a positive number.",
                        f"Use a positive {'integer' if integer else 'number'} for {fields[key]}.",
                        row=index, field=fields[key],
                    ))
            if not str(row.get(fields["chord_path"], "") or "").strip():
                chord_text = str(row.get(fields["chords"], "") or "")
                tokens = [token for bar in chord_text.split() for token in bar.split(",") if token]
                if not tokens:
                    issues.append(_issue(
                        "error", "invalid_chords", "MusiConGen inline chord text is empty.",
                        "Provide whitespace-separated bars containing comma-separated chord labels.",
                        row=index, field=fields["chords"],
                    ))
                else:
                    try:
                        for token in tokens:
                            chord_pitch_indices(token)
                    except ConfigError as exc:
                        issues.append(_issue(
                            "error", "invalid_chords", str(exc),
                            "Use a chord label supported by the MusiConGen conditioning grammar.",
                            row=index, field=fields["chords"],
                        ))
    elif special == "songcomposer_text":
        if "question" not in columns:
            issues.append(_issue("error", "missing_column", "Required column 'question' is missing.", "Add a question column to the manifest.", field="question"))
        if not ({"answer", "answer_path"} & columns):
            issues.append(_issue("error", "missing_column", "SongComposer needs an answer or answer_path column.", "Give each answer inline or as a UTF-8 text file.", field="answer"))
        for index, row in enumerate(rows, start=2):
            if "question" in columns and not str(row.get("question") or "").strip():
                issues.append(_issue("error", "missing_value", "Question is empty.", "Write the instruction for this row.", row=index, field="question"))
            answer = str(row.get("answer") or "").strip()
            answer_path = str(row.get("answer_path") or "").strip()
            if not answer and not answer_path:
                issues.append(_issue("error", "missing_value", "Answer is empty.", "Give the answer inline or as answer_path.", row=index, field="answer"))
            elif answer_path and check_files and not _resolve_file(manifest, answer_path).is_file():
                issues.append(_issue("error", "missing_file", f"Answer file does not exist: {answer_path}", "Fix answer_path or restore the file.", row=index, field="answer_path"))
    elif special == "instruction_text":
        for field in ("instruction", "response"):
            if field not in columns:
                issues.append(_issue("error", "missing_column", f"Required column '{field}' is missing.", f"Add a {field} column to the manifest.", field=field))
        for index, row in enumerate(rows, start=2):
            for field in ("instruction", "response"):
                if field in columns and not str(row.get(field) or "").strip():
                    issues.append(_issue("error", "missing_value", f"{field.capitalize()} is empty.", f"Write the {field} for this row.", row=index, field=field))
    elif special == "muse_jsonl":
        if special_source is None or not special_source.is_file():
            issues.append(_issue(
                "error", "preprocessing_required", "Muse trains from conversation/token JSONL, not raw audio rows.",
                "Tokenize the canonical audio manifest into Muse <AUDIO_n> messages and set the Muse JSONL path.",
            ))
    elif special == "funmusic_parquet":
        if "funmusic_parquet" not in columns:
            issues.append(_issue(
                "error", "preprocessing_required", "FunMusic requires prepacked Parquet shards.",
                "Run InspireMusic make_parquet_list preprocessing, then add funmusic_parquet and split columns.",
            ))
        else:
            found_splits = {str(row.get("split") or "").strip().lower() for row in rows}
            missing_splits = sorted(requirement["splits"] - found_splits)
            if missing_splits:
                issues.append(_issue(
                    "error", "missing_split", f"FunMusic is missing splits: {', '.join(missing_splits)}.",
                    "Provide at least one prepacked train shard and one validation shard.", field="split",
                ))
    else:
        path_columns = (requirement.get("target_column", "audio_path"), *requirement.get("path_columns", ()))
        missing_base = sorted({"id", *path_columns} - columns)
        for field in missing_base:
            issues.append(_issue(
                "error", "missing_column", f"Required canonical column '{field}' is missing.",
                f"Add a {field} column to the manifest.", field=field,
            ))
        for index, row in enumerate(rows, start=2):
            if "id" in columns and not str(row.get("id") or "").strip():
                issues.append(_issue("error", "missing_value", "Example id is empty.", "Assign a stable unique id.", row=index, field="id"))
            for field in (*path_columns, *requirement.get("optional_path_columns", ())):
                path = str(row.get(field) or "").strip()
                if field in path_columns and field in columns and not path:
                    issues.append(_issue("error", "missing_value", f"{field} is empty.",
                                         f"Set {field} to a local file.", row=index, field=field))
                elif path and check_files and not _resolve_file(manifest, path).is_file():
                    issues.append(_issue("error", "missing_file", f"{field} file does not exist: {path}",
                                         "Fix the path or restore the file.", row=index, field=field))
            for alternatives in requirement.get("any", []):
                if not _has_any(row, alternatives):
                    joined = ", ".join(alternatives)
                    issues.append(_issue("error", "missing_conditioning", f"No value in: {joined}.", f"Populate one of {joined}.", row=index, field=alternatives[0]))
            max_duration = requirement.get("max_duration")
            duration = str(row.get("duration_sec") or "").strip()
            if max_duration and duration:
                try:
                    if float(duration) > float(max_duration):
                        issues.append(_issue("error", "duration_too_long", f"Duration {duration}s exceeds {max_duration:g}s.", f"Clip this example to at most {max_duration:g} seconds.", row=index, field="duration_sec"))
                except ValueError:
                    issues.append(_issue("error", "invalid_duration", f"Invalid duration: {duration}", "Use seconds as a number.", row=index, field="duration_sec"))
    if requirement.get("note"):
        issues.append(_issue("info", "backend_note", requirement["note"], "Keep the pinned backend environment and preprocessing assets available."))
    errors = sum(issue["severity"] == "error" for issue in issues)
    return {"backend": backend, "label": label, "compatible": errors == 0, "error_count": errors, "issues": issues}


def validate_canonical_dataset(
    manifest: Path, *, target_backend: str = "all", check_files: bool = True,
    special_source: Path | None = None, config: Any = None,
) -> dict[str, Any]:
    manifest = manifest.resolve()
    if not manifest.is_file():
        raise ConfigError(f"Dataset manifest not found: {manifest}")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    capabilities = dataset_schema_capabilities()
    if target_backend == "all":
        targets = list(capabilities)
        if not targets:
            raise ConfigError("Dataset Validator cannot check 'all' because no backends are registered.")
    else:
        selected = target_backend
        if target_backend == "connected":
            selected = getattr(getattr(config, "trainer", None), "backend", None)
            if not isinstance(selected, str) or not selected:
                raise ConfigError(
                    "Dataset Validator target 'connected' needs a trainer backend. "
                    "Connect a trainer or choose a registered target."
                )
        if not isinstance(selected, str) or selected not in capabilities:
            raise ConfigError(
                f"Unknown dataset validation backend: {selected!r}. "
                "Choose a registered backend from Target Models, or use 'connected' or 'all'."
            )
        targets = [selected]

    reports: list[dict[str, Any]] = []
    for backend in targets:
        capability = capabilities[backend]
        if capability["status"] != "supported" or backend not in REQUIREMENTS:
            reports.append({
                "backend": backend,
                "label": BACKEND_LABELS.get(backend, backend),
                "compatible": None,
                "error_count": 0,
                "issues": [_issue(
                    "warning", "unknown_schema",
                    f"No declared canonical dataset validation schema is available for registered backend '{backend}'; compatibility is unknown.",
                    "Choose a target with a declared schema or implement backend-specific validation in REQUIREMENTS before treating this dataset as validated.",
                )],
                "compatibility_status": "unknown",
                "schema_status": "unknown",
                "schema_capability": capability,
            })
            continue
        report = _validate_backend(backend, manifest, columns, rows, check_files, special_source, config)
        report["compatibility_status"] = "compatible" if report["compatible"] else "incompatible"
        report["schema_status"] = capability["status"]
        report["schema_capability"] = capability
        reports.append(report)
    duplicate_ids = len(rows) - len({str(row.get("id") or "").strip() for row in rows}) if "id" in columns else 0
    global_issues = []
    if not rows:
        global_issues.append(_issue("error", "empty_dataset", "The manifest has no examples.", "Add at least one training row."))
    if duplicate_ids:
        global_issues.append(_issue("error", "duplicate_ids", f"Found {duplicate_ids} duplicate ids.", "Make every id unique.", field="id"))
    unknown_columns = sorted(columns - CANONICAL_COLUMNS - {"funmusic_parquet", "descriptions", "style_prompt"})
    if global_issues or any(report["compatibility_status"] == "incompatible" for report in reports):
        compatibility_status = "incompatible"
    elif any(report["compatibility_status"] == "unknown" for report in reports):
        compatibility_status = "unknown"
    else:
        compatibility_status = "compatible"
    return {
        "schema_version": 1, "manifest": str(manifest), "examples": len(rows),
        "columns": sorted(columns), "unknown_columns": unknown_columns,
        "target_backend": target_backend, "compatible": compatibility_status == "compatible",
        "compatibility_status": compatibility_status,
        "compatibility_scope": "Canonical preflight only; schema declarations and results do not certify model, training, runtime, or hardware readiness.",
        "global_issues": global_issues, "backends": reports,
    }


def write_dataset_validation_report(
    manifest: Path, output: Path, *, target_backend: str, check_files: bool,
    special_source: Path | None = None, config: Any = None,
) -> dict[str, Any]:
    report = validate_canonical_dataset(
        manifest, target_backend=target_backend, check_files=check_files, special_source=special_source, config=config,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
