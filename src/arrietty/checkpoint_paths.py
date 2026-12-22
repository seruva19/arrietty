from __future__ import annotations

from pathlib import Path

from arrietty.checkpoint_catalog import (
    DIFFRHYTHM2_VARIANT_DIRS,
    HEARTLIB_VARIANT_DIRS,
    SHAO_VARIANT_DIRS,
    SONGGENERATION_VARIANT_DIRS,
    VARIANT_REPOS,
    YUE_VARIANT_REPOS,
)


def yue_model_repo(model_variant: str) -> str:
    return YUE_VARIANT_REPOS.get(model_variant, model_variant)


def expected_variant_dir(checkpoints_dir: Path, model_variant: str, *, backend: str = "acestep") -> Path:
    if backend in {"musegran", "midigpt", "ezaudio", "phraseldm", "rule_guided_music"}:
        # These native backends receive an exact provision root or explicit paths;
        # none uses an ACE repository directory derived from its variant name.
        return checkpoints_dir
    if backend in {"magenta_rnn", "notochord", "aria", "music_transformer", "gansynth", "nsynth", "jukebox"}:
        return checkpoints_dir / model_variant
    if backend in {"songbloom", "lumina_t2music", "yue", "yue2", "stable_audio3", "muse", "musicgen", "songgen", "mustango", "audioldm", "audioldm2", "tango", "tango2", "jasco", "magnet", "musicgen_style", "audiogen", "diffrhythm", "minimax_music3", "versband", "notagen", "musicldm", "midi_llm", "mupt", "musemorphose", "riffusion", "pop2piano", "anticipatory", "dance_diffusion", "spectrogram_diffusion", "vampnet", "coconet", "seedvc", "textune", "tunesformer", "themetransformer", "melodyt5", "text2score", "sonicmaster", "orpheus", "giantmusic", "chatmusician", "llambada", "songcomposer", "songecho", "tangoflux", "mlp_singer", "ddsp_svc", "composers_assistant", "stylesinger", "anyaccomp", "lada_band", "yingmusic_singer", "yingmusic_singer_v1", "ddsp_timbre", "midi_ddsp", "ddsp_piano", "prompt_singer", "musecoco", "m2ugen", "rave", "rift_svc", "hq_svc", "samoye_svc", "freesvc", "fish_diffusion", "rvc", "nnsvs", "musika", "arranger", "musicvae", "ming_omni_tts", "tcsinger", "espnet_svs", "acemusic_flash"}:
        return checkpoints_dir / model_variant
    if backend == "songgeneration": return checkpoints_dir / SONGGENERATION_VARIANT_DIRS[model_variant]
    if backend == "diffrhythm2": return checkpoints_dir / DIFFRHYTHM2_VARIANT_DIRS[model_variant]
    if backend == "heartlib": return checkpoints_dir / HEARTLIB_VARIANT_DIRS[model_variant]
    if backend == "shao": return checkpoints_dir / SHAO_VARIANT_DIRS[model_variant]
    if backend == "openmusic": return checkpoints_dir / "qa_mdt"
    if backend == "fluxmusic": return checkpoints_dir
    if backend in {"stable_audio_open", "musecontrollite"}:
        name = "stable-audio-open-1.0" if backend == "stable_audio_open" else "musecontrollite-stable-audio-open-1.0"
        return checkpoints_dir / name
    return checkpoints_dir / VARIANT_REPOS[model_variant].split("/")[-1]
