'''Render concise CLI launch instructions for backend setup pages.

Links are relative to docs/backends/<backend>/README.md. Rendering does not
change configurations or start jobs.
'''
from __future__ import annotations

from arrietty.generation_capabilities import generation_adapter_policy


# Focused reminders from the supplied examples and setup notes. Backends
# without an entry still receive the common generation preparation guidance.
_GENERATION_NOTES: dict[str, str] = {
    'anticipatory': 'Choose `anticipatory.infill_start`, `anticipatory.infill_end` and `anticipatory.control_mode` for the intended infill.',
    'anyaccomp': 'Set `anyaccomp.condition_path` to a 3–30 second stem to accompany.',
    'aria': 'Set `aria.prompt_midi` for generation.',
    'arranger': 'Set `arranger.midi_path` to the MIDI to arrange.',
    'audiox': 'Choose `audiox.prompt` and any `audiox.video_path` or `audiox.audio_condition_path` inputs for the intended conditioning.',
    'coconet': 'Choose `coconet.completion_mode` and the inputs needed for that mode.',
    'composers_assistant': 'Set `composers_assistant.midi_path` and the measure and track selection.',
    'dance_diffusion': 'Choose `dance_diffusion.generation_mode` and supply a source recording for variation.',
    'ddsp_piano': 'Set `ddsp_piano.midi_path` to the MIDI to render.',
    'ddsp_svc': 'Set `ddsp_svc.source_path` to the source recording.',
    'ddsp_timbre': 'Set `ddsp_timbre.source_path` to the monophonic source recording.',
    'deepafx_st': 'Set `deepafx_st.source_wav_path` and `deepafx_st.reference_wav_path` to the source and style-reference WAVs.',
    'diffsinger': 'Set `diffsinger.input_json` to the phoneme input for generation.',
    'espnet_svs': 'Fill `espnet_svs.notes`, `espnet_svs.note_durations` and `espnet_svs.note_phones`, and select the singer.',
    'fish_diffusion': 'Set `fish_diffusion.source_path`; choose `fish_diffusion.speaker` when needed for the adapter.',
    'folkrnn': 'Supply `folkrnn.checkpoint_path` and choose `folkrnn.output_path` for ABC output.',
    'freesvc': 'Set `freesvc.source_path` and choose the reference and speaker settings for the intended voice.',
    'hq_svc': 'Set `hq_svc.source_path` and choose the reference and speaker settings for the intended voice.',
    'jasco': 'Choose the `audiocraft` chord and drum controls needed for the intended generation.',
    'jukebox': 'Use `jukebox.generation_mode: coarse_preview`; hierarchical generation is unsupported.',
    'lada_band': 'Set exactly one of `lada_band.vocal_path` and `lada_band.vocal_tokens_path`. WAV output also needs a separately attached MuCodec component at `lada_band.codec_component_root`.',
    'llambada': 'Set `llambada.vocal_path` and choose `llambada.seconds` for generation.',
    'melodyt5': 'Choose `melodyt5.task` and the appropriate `melodyt5.input_abc` and `melodyt5.output_prefix`.',
    'midi_ddsp': 'Set `midi_ddsp.midi_path` to the MIDI to render.',
    'midi_llm': 'Set a nonblank `eval.style_prompt` describing the MIDI to generate.',
    'midigpt': 'Set `midigpt.input_midi` and choose `midigpt.output_midi`; reconcile `midigpt.adapter_path` with the selected artifact.',
    'minimax_music3': 'Check the `minimax_music3` component settings and `minimax_music3.ar_adapter_path` for the selected artifacts.',
    'mlp_singer': 'Set `mlp_singer.midi_path` and `mlp_singer.lyrics_path` for generation.',
    'moonbeam': 'Continuation is supported; conditional and infill modes are unsupported because required assets are unpublished.',
    'mulacover': 'Choose `mulacover.conditioning_mode` and matching inputs; the MIDI example uses `mulacover.melody_midi` and `mulacover.chord_midi`.',
    'mupt': 'Set `eval.style_prompt` to the ABC header used to continue a score.',
    'musecoco': 'Set `musecoco.prompt` and/or the desired attribute controls.',
    'musecontrollite': 'For Prompt Suites, provide a nonblank case `style_prompt` and explicit `seeds`. Control audio comes from the first `dataset.manifest_csv` row via `musecontrol.reference_audio_column` or its `audio_path` fallback.',
    'music_transformer': 'For a primer or melody variant, configure `music_transformer.primer_midi` or `music_transformer.melody_midi` as appropriate.',
    'musicgen': 'Set `eval.style_prompt` for text-only generation.',
    'musicgen_style': 'Configure `audiocraft.reference_audio` and the style controls for the intended conditioning.',
    'musicvae': 'Choose `musicvae.mode`; reconstruction uses `musicvae.input_midi`, while interpolation also uses `musicvae.input_midi_end`.',
    'nnsvs': 'Set `nnsvs.score_path` to the score or full-context labels for generation.',
    'nsynth': 'Set `nsynth.source_audio`; `nsynth.source_audio_end` is used for interpolation.',
    'pop2piano': 'Provide the input recording required for generation.',
    'prompt_singer': 'Set `prompt_singer.phones` and `prompt_singer.phone_durations`, plus `prompt_singer.notes` or `prompt_singer.melody_path`.',
    'rave': 'Set `rave.source_path` to the recording to resynthesise.',
    'rift_svc': 'Set `rift_svc.source_path` and choose the speaker when needed.',
    'rule_guided_music': 'Configure `rule_guided_music.target_rules_json` and the relevant checkpoints; generation writes MIDI.',
    'rvc': 'Set `rvc.source_path` and choose the speaker when needed.',
    'samoye_svc': 'Set `samoye_svc.source_path` and choose the reference and speaker settings for the intended voice.',
    'seedvc': 'Set both `seedvc.source_audio` and `seedvc.reference_audio` for conversion.',
    'songbloom': 'For Prompt Suites, use case `reference_audio`, not a nonblank `style_prompt`, for prompt audio. Scalar generation prefers `eval.reference_audio` to the legacy style-prompt path.',
    'songecho': 'Set `songecho.melody_path` and the prompt for generation.',
    'sonicmaster': 'Set `sonicmaster.source_audio` and the instruction in `sonicmaster.prompt`.',
    'spectrogram_diffusion': 'Provide the MIDI score used as the generation condition.',
    'stylesinger': 'Set `stylesinger.reference_path` and the phone, note and duration fields for the score.',
    'tcsinger': 'Choose `tcsinger.mode`, the score and `tcsinger.reference_path`; transfer mode also needs reference annotations.',
    'text2score': 'Set `text2score.plan` to the plan text or its text-file path.',
    'themetransformer': 'Set `themetransformer.theme_midi`; set `themetransformer.tempo` for a theme outside the bundled table.',
    'tria': 'Set `tria.rhythm_wav` and `tria.timbre_wav`, and choose `tria.output_wav`.',
    'ultimate_drums': 'Set `ultimate_drums.condition_midi` and choose `ultimate_drums.output_midi`.',
    'vampnet': 'Choose `vampnet.stage` and the mask controls; provide source audio when the mask retains it.',
    'versband': 'Set `versband.reference_audio_path`, or a Prompt Suite case `reference_audio`, to an existing vocal and prepare matching manifest features.',
    'vidmuse': 'Provide the video input required by the generation recipe.',
    'yingmusic_singer': 'Set `yingmusic_singer.melody_path` and `yingmusic_singer.target_text`, and choose the voice-reference settings.',
    'yingmusic_singer_v1': 'Set `yingmusic_singer_v1.melody_path` and `yingmusic_singer_v1.target_text`, and choose the voice-reference settings.',
    'acestep_captioner': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`; native use also requires a complete local checkpoint.',
    'moss_music': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`; native use also requires a complete local checkpoint.',
    'music_flamingo': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'audio_flamingo_3': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'qwen3_omni_30b': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`; native use requires a local Qwen3-Omni-30B-A3B-Captioner snapshot.',
    'laion_music_whisper': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'sonicverse': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'futga': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'blap': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'lp_music_caps': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'musilingo': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'songprep': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'songformer': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'tempo_rl_music': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`.',
    'mufun': 'Set `music_captioning.source_audio` to an audio file or folder, or provide `dataset.manifest_csv`; native use also requires local MuFun and Whisper snapshots.',
    'yue': 'For ICL generation, set `yue.audio_prompt_path` and a valid reference time window.',
}


def render_run_section(backend: str, *, config_path: str | None = None) -> list[str]:
    '''Return Markdown lines for one backend; fail closed on unknown policies.'''
    try:
        policy = generation_adapter_policy(backend)
    except KeyError as exc:
        raise ValueError(f'Unknown backend: {backend}') from exc
    if policy not in {'required', 'optional-base'} and not (
        backend == 'yue2' and policy == 'branch-specific'
    ):
        raise ValueError(f'Unhandled generation adapter policy {policy!r} for {backend}')

    config_path = config_path or f'configs/{backend}/example.yaml'
    lines = [
        '## Run from the CLI',
        '',
        'From the checkout root, edit the '
        f'[example configuration](../../../{config_path}) for training data, assets, '
        'generation inputs and outputs. If you use a complete copy elsewhere, update '
        '`--config` and its relative paths. Relative YAML paths resolve from the config '
        'file directory; relative `--config` and `--adapter` paths resolve from the '
        'shell working directory. See [dataset paths](../../common/datasets.md) for '
        'manifest entries.',
        '',
        'Train (`run_mode: train`, or omit it):',
        '',
        '```bash',
        f'arrietty train --config {config_path}',
        '```',
        '',
        'Keep the complete existing `eval` recipe and backend settings; add the prompts, '
        'inputs and branch settings needed for generation. A training-only example or '
        'empty `eval` may be insufficient. `generate` selects `run_mode: generate`. '
        '`eval.compare_base` requests comparisons, not standalone base mode; set it '
        'to `false` if no comparison is wanted.',
        '',
    ]
    note = _GENERATION_NOTES.get(backend)
    if note:
        lines.extend([f'**Generation note:** {note}', ''])

    lines.extend([
        'For adapted generation, replace `path/to/your/trained-adapter` with a '
        'compatible artifact (file or directory, depending on the backend). '
        '`--adapter` overrides `eval.adapter_path`; it does not clear other '
        'adapter paths.',
        '',
        '```bash',
        f"arrietty generate --config {config_path} --adapter 'path/to/your/trained-adapter'",
        '```',
        '',
    ])

    if policy == 'required':
        lines.extend([
            '**Standalone base generation is unsupported:** this backend requires an '
            'adapter, even when comparison is enabled.',
            '',
        ])
    elif policy == 'optional-base':
        lines.extend([
            '**Standalone base generation:** set `eval.adapter_path` to `null` and clear '
            'any other configured adapter paths, including backend-specific fields. '
            'Keep the generation inputs and settings.',
            '',
            '```bash',
            f'arrietty generate --config {config_path}',
            '```',
            '',
        ])
    else:
        lines.extend([
            '**YuE2 branch adapters:** set `yue2.generation_mode: adapter`, clear '
            '`eval.adapter_path`, and set `eval.ar_adapter_path` and/or '
            '`eval.nar_adapter_path` as appropriate for the objective and companion. '
            '`--adapter` selects adapter mode but does not clear branch paths.',
            '',
            '```bash',
            f'arrietty generate --config {config_path}',
            '```',
            '',
            '**YuE2 base generation:** set `eval.ar_adapter_path` and '
            '`eval.nar_adapter_path` to `null`. Use `yue2.nar_companion: none`. `--base-model` selects the '
            'text-conditioned acoustic path, sets `generation_mode="base"` and `nar_companion="none"` and clears `eval.adapter_path` automatically; '
            'do not combine it with `--adapter`.',
            '',
            '```bash',
            f'arrietty generate --config {config_path} --base-model',
            '```',
            '',
        ])
    return lines
