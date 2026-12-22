from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path


MODELS = {
    'acestep_captioner': {
        'acestep_captioner_11b': 'ACE-Music/acestep-captioner',
        'acestep_transcriber': 'ACE-Music/acestep-transcriber',
    },
    'moss_music': {
        'moss_music_8b_instruct': 'OpenMOSS-Team/MOSS-Music-8B-Instruct',
        'moss_music_8b_thinking': 'OpenMOSS-Team/MOSS-Music-8B-Thinking',
    },
    'mufun': {
        'mufun_instruct': 'Yi3852/MuFun-Instruct',
        'mufun_acestep': 'Yi3852/MuFun-ACEStep',
    },
    'music_flamingo': {
        'music_flamingo_2601': 'nvidia/music-flamingo-2601-hf',
        'music_flamingo_think_2601': 'nvidia/music-flamingo-think-2601-hf',
    },
    'audio_flamingo_3': {
        'audio_flamingo_3_hf': 'nvidia/audio-flamingo-3-hf',
    },
    'qwen3_omni_30b': {
        'qwen3_omni_30b_captioner': 'Qwen/Qwen3-Omni-30B-A3B-Captioner',
    },
    'laion_music_whisper': {
        'laion_music_whisper': 'laion/music-whisper',
        'vocal_music_whisper': 'TTS-AGI/vocal-music-whisper',
    },
    'tempo_rl_music': {
        'tempo_rl_singletask_music': 'Kaousheik/tempo-rl-singletask-music',
    },
    'sonicverse': {'sonicverse_base': 'amaai-lab/SonicVerse'},
    'futga': {'futga_7b': 'JoshuaW1997/FUTGA'},
    'blap': {'blap_music': 'Tino3141/blap'},
    'lp_music_caps': {'lp_music_caps_transfer': 'seungheondoh/lp-music-caps'},
    'musilingo': {
        'musilingo_long_v1': 'm-a-p/MusiLingo-long-v1',
        'musilingo_short_v1': 'm-a-p/MusiLingo-short-v1',
    },
    'songprep': {'songprep_7b': 'tencent/SongPrep-7B'},
    'songformer': {'songformer_base': 'ASLP-lab/SongFormer'},
}
PRECISIONS = ('bf16', 'fp16', 'int8', 'nf4_4bit')
MAX_AUDIO_SECONDS = {
    'music_flamingo': 1200,
    'audio_flamingo_3': 600,
    'laion_music_whisper': 30,
    'tempo_rl_music': 60,
    'blap': 30,
    'lp_music_caps': 10,
}
CLASSIC_CAPTIONERS = frozenset({'sonicverse', 'futga', 'blap', 'lp_music_caps'})
WINDOWED_CAPTIONERS = frozenset({'blap', 'lp_music_caps'})
STRUCTURE_ANNOTATORS = frozenset({'songprep', 'songformer'})
SPECIALIZED_CAPTIONERS = STRUCTURE_ANNOTATORS | {'musilingo'}


def window_defaults(backend: str, variant: str = '') -> dict[str, float | bool]:
    if backend == 'music_flamingo':
        return {'window_sec': 1200.0, 'hop_sec': 1200.0, 'full_song_mode': True}
    if backend == 'audio_flamingo_3':
        return {'window_sec': 600.0, 'hop_sec': 600.0, 'full_song_mode': True}
    if backend in WINDOWED_CAPTIONERS:
        seconds = float(MAX_AUDIO_SECONDS[backend])
        return {'window_sec': seconds, 'hop_sec': seconds, 'full_song_mode': False}
    if backend == 'tempo_rl_music':
        return {'window_sec': 60.0, 'hop_sec': 60.0, 'full_song_mode': False}
    full_song = backend != 'laion_music_whisper' and variant != 'musilingo_short_v1'
    return {'window_sec': 30.0, 'hop_sec': 25.0, 'full_song_mode': full_song}


@dataclass(slots=True)
class MusicCaptioningConfig:
    engine: str = 'cpu'
    source_audio: Path | None = None
    native_checkpoint: Path | None = None
    precision: str = 'bf16'
    window_sec: float = 30.0
    hop_sec: float = 25.0
    full_song_mode: bool = True
    question: str = ''

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, base_dir: Path,
                  backend: str = '', variant: str = '') -> MusicCaptioningConfig:
        data = {} if data is None else data
        if not isinstance(data, dict):
            raise ConfigError('music_captioning must be a mapping.')
        values = {**window_defaults(backend, variant),
                  **{key: data[key] for key in ('engine', 'precision', 'window_sec', 'hop_sec', 'full_song_mode', 'question')
                     if key in data}}
        if (backend in MAX_AUDIO_SECONDS and 'window_sec' in data and 'hop_sec' not in data
                and type(data['window_sec']) in (int, float)):
            values['hop_sec'] = min(values['hop_sec'], data['window_sec'])
        for key in ('source_audio', 'native_checkpoint'):
            values[key] = _coerce_path(data.get(key), base_dir=base_dir)
        settings = cls(**values)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.engine not in ('cpu', 'native'):
            raise ConfigError('music_captioning.engine must be cpu or native.')
        if self.precision not in PRECISIONS:
            raise ConfigError(f'music_captioning.precision must be one of {", ".join(PRECISIONS)}.')
        for value in (self.window_sec, self.hop_sec):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ConfigError('Music captioning window and hop must be positive finite seconds.')
        if self.hop_sec > self.window_sec:
            raise ConfigError('Music captioning hop_sec must be at most window_sec.')
        if type(self.full_song_mode) is not bool:
            raise ConfigError('music_captioning.full_song_mode must be a boolean.')
        if not isinstance(self.question, str):
            raise ConfigError('music_captioning.question must be text.')


def validate_music_captioning(config: Any, *, deferred_audio_input: bool = False) -> None:
    from arrietty.configs.model_optimization import validate_native_model_engine

    backend = config.trainer.backend
    if config.trainer.model_variant not in MODELS[backend]:
        raise ConfigError(f'Unknown {backend} variant: {config.trainer.model_variant}')
    config.music_captioning.validate()
    validate_native_model_engine(config, config.music_captioning.engine)
    limit = MAX_AUDIO_SECONDS.get(backend)
    if limit is not None and config.music_captioning.window_sec > limit:
        raise ConfigError(f'{backend} window_sec must be at most {limit} seconds.')
    if backend in STRUCTURE_ANNOTATORS and not config.music_captioning.full_song_mode:
        raise ConfigError(f'{backend} requires full-song analysis.')
    if (backend == 'songformer' and config.music_captioning.precision in {'int8', 'nf4_4bit'}
            and getattr(config.trainer, 'quantization_mode', 'none') == 'none'):
        raise ConfigError('SongFormer does not support int8 or NF4 quantization.')
    if config.trainer.auto_download_checkpoints:
        raise ConfigError('Music captioning checkpoints must be provisioned locally.')
    if config.run_mode == 'train' and config.dataset.manifest_csv is None:
        raise ConfigError('Music captioning training requires a CSV manifest.')
    if (config.run_mode == 'generate' and not deferred_audio_input
            and config.music_captioning.source_audio is None and config.dataset.manifest_csv is None):
        raise ConfigError('Music captioning generation requires a source audio file/folder or a CSV manifest.')
