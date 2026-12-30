from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path

MUSIC_VARIANTS = {
    'mt3': ('mt3_ismir2021',),
    'muscriptor': ('muscriptor_base',),
    'sheetsage2': ('sheetsage2_lead_sheet',),
    'mert_v2': ('mert_v2_fullsong',),
    'clamp3': ('clamp3_saas',),
    'muq': ('muq_large_msd', 'muq_mulan_large'),
    'yourmt3_plus': ('yourmt3_plus_moe',),
}
TRANSCRIPTION = frozenset(('mt3', 'muscriptor', 'sheetsage2', 'yourmt3_plus'))
REPRESENTATION = frozenset(MUSIC_VARIANTS) - TRANSCRIPTION
VOCAL_VARIANTS = {
    'soulx_singer': ('soulx_singer_base', 'soulx_singer_svc'),
    'vocalrender': ('vocalrender_base', 'vocalrender_pro'),
    'humaneness_sv': ('humaneness_sv_0_1_alpha',),
}
SOULX_SVC = 'soulx_singer_svc'
MIDI_INPUT = frozenset({'fluidsynth', 'clamp3', 'mmt', *VOCAL_VARIANTS})

FOLEY_VARIANTS = {
    'mmaudio': ('mmaudio_large_44k_v2',),
    'thinksound': ('thinksound_base',),
    'prismaudio': ('prismaudio_base',),
    'hunyuanvideo_foley': ('hunyuanvideo_foley_xxl',),
    'foleyworld': ('foleyworld_base',),
    'controlfoley': ('controlfoley_base',),
    'omniaudio_360': ('omniaudio_360_foa',),
}
FOLEY_SVC_VARIANTS = {
    **FOLEY_VARIANTS,
    'so_vits_svc': ('so_vits_svc_4_1',),
    'vevo_1_5': ('vevo_1_5_singing',),
    'step_audio_editx': ('step_audio_editx_3b',),
}
VIDEO_INPUT = frozenset(FOLEY_VARIANTS)

OPEN_GENERATION_VARIANTS = {
    'melodyflow': ('melodyflow_t24_30secs',),
    'jam_0_5': ('jam_0_5_base',),
    'make_an_audio_2': ('make_an_audio_2_base',),
    'auffusion': ('auffusion_full',),
    'mmt': ('mmt_sod',),
    'moss_soundeffect_v2': ('moss_soundeffect_v2_base',),
    'mimo_audio': ('mimo_audio_7b_instruct',),
    'kimi_audio': ('kimi_audio_7b_instruct',),
    'stable_audio_open_small': ('stable_audio_open_small_base',),
    'audio_omni': ('audio_omni_base',),
    'open_qwen_music': ('open_qwen_music_3b',),
    'openbeats1': ('openbeats1_3b',),
    'groovamusic': ('groovamusic_producer_3b',),
    'musicgen_stem': ('musicgen_stem_6cb', 'musicgen_stem_7cb'),
    'stage': ('stage_stem_base',),
    'qwen3_tts': (
        'qwen3_tts_1_7b_base',
        'qwen3_tts_1_7b_custom_voice',
        'qwen3_tts_1_7b_voice_design',
        'qwen3_tts_0_6b_base',
    ),
    'voxcpm2': ('voxcpm2_48k',),
}

VARIANTS = {
    **OPEN_GENERATION_VARIANTS,
    **VOCAL_VARIANTS,
    **MUSIC_VARIANTS,
    **FOLEY_SVC_VARIANTS,
    "demucs": ("htdemucs", "htdemucs_ft", "htdemucs_6s"),
    "bs_roformer": ("bs_roformer_vocals", "mel_band_roformer_karaoke", "bs_roformer_sw"),
    "sam_audio": ("sam_audio_base", "sam_audio_large"),
    "apollo": ("apollo_universal",),
    "clearervoice": ("mossformer2_se_48k", "mossformer2_sr_48k"),
    "flashsr": ("flashsr_48k",),
    "scnet": ("scnet_4stems_fullness", "scnet_4stems_bleedless"),
    "deformer": ("deformer_s", "deformer_m"),
    "mimi": ("mimi_24k_8q",),
    "xcodec2": ("xcodec2_16k_50hz",),
    "text2midi": ("text2midi_base",),
    "basic_pitch": ("basic_pitch_icassp2022",),
    "fluidsynth": ("fluidsynth_sf2",),
}
MIDI_OUTPUT = frozenset({"text2midi", "basic_pitch", "mmt"}) | TRANSCRIPTION
AUDIO_INPUT = (frozenset(VARIANTS) - VIDEO_INPUT - {"text2midi", "fluidsynth", "vocalrender", "humaneness_sv"}
               - (OPEN_GENERATION_VARIANTS.keys() - {
                   "melodyflow", "mimo_audio", "kimi_audio", "audio_omni", "open_qwen_music",
                   "openbeats1", "musicgen_stem", "stage", "qwen3_tts", "voxcpm2",
               }))
STEMS = {
    "demucs": ("vocals", "drums", "bass", "other", "guitar", "piano"),
    "bs_roformer": ("vocals", "drums", "bass", "other", "guitar", "piano"),
    "scnet": ("vocals", "drums", "bass", "other"),
    "deformer": (
        "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
        "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
    ),
}
BS_ROFORMER_TWO_STEM_VARIANTS = frozenset({
    "bs_roformer_vocals",
    "mel_band_roformer_karaoke",
    "bs_roformer_viperx_1297",
    "bs_roformer_ep_317_1297",
})


def expected_stems_for_variant(backend: str, variant: str = "") -> tuple[str, ...]:
    """Return the canonical stem names expected for a separation backend/variant pair."""
    if backend == "bs_roformer":
        if variant in BS_ROFORMER_TWO_STEM_VARIANTS:
            return ("vocals", "other")
        return STEMS["bs_roformer"]
    if backend in STEMS:
        return STEMS[backend]
    return ()


@dataclass(slots=True)
class AudioMidiConfig:
    engine: str = "cpu"
    source_audio: Path | None = None
    source_video: Path | None = None
    native_runner: Path | None = None
    midi_path: Path | None = None
    soundfont: Path | None = None
    upstream_source: Path | None = None
    native_checkpoint: Path | None = None
    prompt: str = ""
    lyrics: str = ""
    reference_audio: Path | None = None
    score_path: Path | None = None
    reference_score: Path | None = None
    codec_path: Path | None = None
    native_training_input: Path | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, base_dir: Path) -> AudioMidiConfig:
        data = data or {}
        paths = {key: _coerce_path(data.get(key), base_dir=base_dir)
                 for key in ("source_audio", "source_video", "native_runner", "midi_path",
                             "soundfont", "upstream_source", "native_checkpoint", "reference_audio",
                             "score_path", "reference_score", "codec_path", "native_training_input")}
        return cls(engine=str(data.get("engine", "cpu")), prompt=str(data.get("prompt", "")),
                   lyrics=str(data.get("lyrics", "")), **paths)


def validate_audio_midi(config: Any) -> None:
    from arrietty.configs.model_optimization import validate_native_model_engine

    name = config.trainer.backend
    if config.trainer.model_variant not in VARIANTS[name]:
        raise ConfigError(f"Unknown {name} variant: {config.trainer.model_variant}")
    if config.audio_midi.engine not in {"cpu", "native"}:
        raise ConfigError("Audio/MIDI engine must be cpu or native.")
    validate_native_model_engine(config, config.audio_midi.engine)
    from arrietty.configs.music_policies import preference_training

    if config.run_mode == "train" and config.dataset.manifest_csv is None and not preference_training(config):
        raise ConfigError(f"{name} fitting requires a CSV manifest.")
