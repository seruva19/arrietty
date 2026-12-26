from __future__ import annotations

from arrietty.graph_control_flow import (
    DEFAULT_BATCH_GLOB,
    MAX_BATCH_ITEMS,
    SWITCH_METRICS,
    SWITCH_OPERATORS,
)
from arrietty.graph_execution import AUDIO_UTILITY_TYPES, MULTI_INPUT_AUDIO_UTILITY_TYPES, STEM_PORT_NAMES
from arrietty.graph_layout import DEFAULT_NODE_POSITIONS


def _field(key, label, kind, default, *, options=None, bounds=None, help_text=None, section=None):
    field = {"key": key, "label": label, "kind": kind, "default": default}
    if options:
        field["options"] = options
    if bounds:
        field.update(zip(("min", "max"), bounds, strict=True))
    if help_text:
        field["help"] = help_text
    if section:
        field["section"] = section
    return field


_STEM_MIXER_BUSES = (*STEM_PORT_NAMES, "audio")
_STEM_BUS_LABELS = {
    "ac_guitar": "Acoustic Guitar",
    "e_guitar": "Electric Guitar",
    "pitched_perc": "Pitched Perc",
    "sfx": "SFX",
    "audio": "Extra Audio",
}


def _bus_label(bus: str) -> str:
    return _STEM_BUS_LABELS.get(bus, bus.replace("_", " ").capitalize())


def _stem_mixer_fields():
    fields = [
        _field("peak_limit_dbtp", "True-peak ceiling (dBTP)", "number", -1.0, bounds=(-30, 0), section="Master"),
        _field("normalize_lufs", "Normalize integrated loudness", "boolean", False, section="Master"),
        _field("target_lufs", "Target loudness (LUFS)", "number", -14.0, bounds=(-60, 0), section="Master"),
        _field("target_sample_rate", "Target sample rate (0 = auto)", "integer", 0, bounds=(0, 192000), section="Master"),
        _field("target_channels", "Output channels", "select", "stereo", options=["stereo", "mono"], section="Master"),
        _field("align_mode", "Length alignment", "select", "pad_longest", options=["pad_longest", "trim_shortest"], section="Master"),
        _field("format", "Export format", "select", "wav", options=["wav", "flac", "mp3"], section="Master"),
    ]
    for bus in _STEM_MIXER_BUSES:
        label = _bus_label(bus)
        section = f"{label} Bus"
        fields.extend((
            _field(f"{bus}_gain_db", f"{label} gain (dB)", "number", 0.0, bounds=(-48, 12), section=section),
            _field(f"{bus}_pan", f"{label} pan (-1 L .. +1 R)", "number", 0.0, bounds=(-1, 1), section=section),
            _field(f"{bus}_mute", f"{label} mute", "boolean", False, section=section),
            _field(f"{bus}_solo", f"{label} solo", "boolean", False, section=section),
            _field(f"{bus}_invert_phase", f"{label} invert phase", "boolean", False, section=section),
        ))
    return fields


_AUDIO_PATH = _field("path", "Audio file", "path", "", help_text="Supply a local file or connect an audio input.")
_SILENCE = _field("silence_db", "Silence threshold (dBFS)", "number", -45, bounds=(-100, 0))
_LRC = _field("lrc_path", "Timed lyrics (.lrc)", "path", "")
_SPEC = {
    "audio_source": ("Audio Source", "Supply a local audio file to an audio or collection input.", [_AUDIO_PATH]),
    "audio_analyzer": ("Audio Analyzer", "Measure estimated tempo, key and F0, sample RMS, peak and duration. "
                       "Unknown estimates are blank in the manifest.", [
        _AUDIO_PATH,
        _field("estimate_bpm", "Spectral flux tempo", "boolean", False),
        _field("estimate_key", "Chroma key estimate", "boolean", False),
        _field("integrated_lufs", "Integrated loudness", "boolean", False),
        _field("true_peak", "4× true peak", "boolean", False),
    ]),
    "audio_slicer": ("Audio Slicer", "Write WAV clips and a manifest with source-relative segment bounds. "
                     "Beat mode uses onset candidates with a time-bound fallback. Combined mode also trims silence.", [
        _AUDIO_PATH, _field("mode", "Slice mode", "select", "beat_and_silence", options=["beat_and_silence", "beat", "silence"]),
        _field("beat_aligned", "Align cuts to onsets", "boolean", False),
        _field("lrc_sync", "Synchronize cuts to timed lyrics", "boolean", False), _LRC,
        _field("regions_json", "Song regions JSON (from Regions Editor)", "multiline", ""),
        _field("min_sec", "Minimum clip (s)", "number", 0.5, bounds=(0.01, 3600)),
        _field("max_sec", "Maximum clip (s)", "number", 30, bounds=(0.01, 3600)),
        _SILENCE, _field("min_silence_sec", "Minimum silence (s)", "number", 0.35, bounds=(0.01, 30)),
    ]),
    "lyrics_aligner": ("Lyrics Aligner", "Import timed LRC/SRT or align plain text using uniform spacing, energy onsets "
                       "or local Whisper word timestamps. A caption manifest may supply lyrics per row.", [
        _AUDIO_PATH, _field("lyrics", "Lyrics or transcript", "multiline", ""),
        _field("lyrics_path", "Lyrics, LRC or SRT file", "path", ""),
        _field("mode", "Alignment mode", "select", "onset", options=["uniform", "onset", "whisper", "ctc_forced"]),
        _field("whisper_checkpoint", "Local Whisper .pt", "path", "",
               help_text="Whisper mode requires openai-whisper, FFmpeg and a caller-provisioned trusted .pt file. "
                         "CPU execution uses no asset downloads. WhisperX-exported SRT can be imported directly."),
    ]),
    "audio_inspector": ("Audio Inspector", "Write JSON and SVG with waveform, mel bands, integrated loudness, "
                        "4× estimated true peak, clipping and silence.", [_AUDIO_PATH, _SILENCE]),
    "audio_postprocess": ("Audio Postprocess", "Apply fades, integrated loudness gain and a soft-knee true-peak ceiling. "
                          "The ceiling takes precedence when the loudness target is unattainable. MP3 encoding can "
                          "change measured peaks.", [
        _AUDIO_PATH, _field("target_lufs", "Integrated target (LUFS)", "number", -16, bounds=(-60, 0)),
        _field("loudness_mode", "Loudness algorithm", "select", "default", options=["default", "bs1770"]),
        _field("true_peak_db", "BS.1770 peak ceiling (dBTP)", "number", -1, bounds=(-30, 0),
               help_text="Limits peaks during BS.1770 loudness normalization only."),
        _field("phase_flip_prob", "Polarity flip probability", "number", 0.0, bounds=(0, 1)),
        _field("random_gain_db", "Gain jitter (dB)", "number", 0.0, bounds=(0, 6)),
        _field("augmentation_seed", "Augmentation seed", "integer", 0, bounds=(0, 4294967295)),
        _field("peak_limit_dbtp", "Default limiter peak ceiling (dBTP)", "number", -1, bounds=(-30, 0),
               help_text="Sets the soft-knee true-peak limiter ceiling in default loudness mode only."),
        _field("fade_in_sec", "Fade in (s)", "number", 0, bounds=(0, 3600)),
        _field("fade_out_sec", "Fade out (s)", "number", 0, bounds=(0, 3600)),
        _field("format", "Export format", "select", "wav", options=["wav", "flac", "mp3"]),
    ]),
    "audio_stem_mixer": (
        "Stem Mixer",
        "Mix N separated or parallel audio stems (classic 5, Demucs 6, DeFormer 12, and dynamic aux buses) with per-bus gain, pan, mute/solo, phase invert, sample-rate alignment and transparent true-peak limiting.",
        _stem_mixer_fields(),
    ),
    "audio_dataset_manifest": ("Dataset Manifest", "Merge, filter, deduplicate and validate a trainer-ready CSV. "
                         "Connected rows come first and deduplication retains the first match.", [
        _field("enrich_metadata", "Add music and loudness metadata", "boolean", False), _LRC,
        _field("manifest_paths", "Additional CSV paths (one per line)", "multiline", ""),
        _field("match_mode", "Match mode", "select", "glob", options=["glob", "contains", "exact"]),
        _field("match_column", "Column", "string", ""),
        _field("include_pattern", "Include pattern", "multiline", ""),
        _field("exclude_pattern", "Exclude pattern", "multiline", ""),
        _field("min_examples", "Minimum rows", "integer", 1, bounds=(1, 100000)),
        _field("dedupe", "Deduplicate by", "select", "path", options=["none", "id", "path", "sha256"]),
    ]),
    "audio_eq": (
        "Parametric EQ",
        "4-band RBJ biquad parametric EQ (Low/High shelf + 2x Bell) with optional 2nd-order HPF/LPF filters and output gain.",
        [
            _AUDIO_PATH,
            _field("hpf_hz", "High-pass cutoff (Hz, 0 = off)", "number", 0.0, bounds=(0.0, 12000.0), section="Filters"),
            _field("lpf_hz", "Low-pass cutoff (Hz, 0 = off)", "number", 0.0, bounds=(0.0, 24000.0), section="Filters"),
            _field("low_freq_hz", "Low shelf frequency (Hz)", "number", 100.0, bounds=(20.0, 1000.0), section="Low Shelf"),
            _field("low_gain_db", "Low shelf gain (dB)", "number", 0.0, bounds=(-24.0, 24.0), section="Low Shelf"),
            _field("low_q", "Low shelf Q", "number", 0.707, bounds=(0.1, 10.0), section="Low Shelf"),
            _field("mid1_freq_hz", "Mid 1 frequency (Hz)", "number", 500.0, bounds=(40.0, 8000.0), section="Mid 1 Bell"),
            _field("mid1_gain_db", "Mid 1 gain (dB)", "number", 0.0, bounds=(-24.0, 24.0), section="Mid 1 Bell"),
            _field("mid1_q", "Mid 1 Q", "number", 1.0, bounds=(0.1, 18.0), section="Mid 1 Bell"),
            _field("mid2_freq_hz", "Mid 2 frequency (Hz)", "number", 2500.0, bounds=(100.0, 16000.0), section="Mid 2 Bell"),
            _field("mid2_gain_db", "Mid 2 gain (dB)", "number", 0.0, bounds=(-24.0, 24.0), section="Mid 2 Bell"),
            _field("mid2_q", "Mid 2 Q", "number", 1.0, bounds=(0.1, 18.0), section="Mid 2 Bell"),
            _field("high_freq_hz", "High shelf frequency (Hz)", "number", 8000.0, bounds=(1000.0, 20000.0), section="High Shelf"),
            _field("high_gain_db", "High shelf gain (dB)", "number", 0.0, bounds=(-24.0, 24.0), section="High Shelf"),
            _field("high_q", "High shelf Q", "number", 0.707, bounds=(0.1, 10.0), section="High Shelf"),
            _field("output_gain_db", "Output gain (dB)", "number", 0.0, bounds=(-24.0, 24.0), section="Output"),
            _field("format", "Export format", "select", "wav", options=["wav", "flac"], section="Output"),
        ],
    ),
    "audio_dynamics": (
        "Dynamics (Comp/Limit)",
        "Feed-forward soft-knee compressor with gain-reduction telemetry and lookahead true-peak ceiling limiter.",
        [
            _AUDIO_PATH,
            _field("threshold_db", "Threshold (dBFS)", "number", -18.0, bounds=(-60.0, 0.0), section="Compressor"),
            _field("ratio", "Ratio (:1)", "number", 3.0, bounds=(1.0, 20.0), section="Compressor"),
            _field("knee_db", "Soft knee (dB)", "number", 6.0, bounds=(0.0, 24.0), section="Compressor"),
            _field("attack_ms", "Attack (ms)", "number", 10.0, bounds=(0.1, 500.0), section="Compressor"),
            _field("release_ms", "Release (ms)", "number", 120.0, bounds=(5.0, 2000.0), section="Compressor"),
            _field("makeup_gain_db", "Makeup gain (dB)", "number", 0.0, bounds=(-12.0, 24.0), section="Compressor"),
            _field("limiter_enabled", "Enable lookahead limiter", "boolean", True, section="Limiter"),
            _field("peak_limit_dbtp", "True-peak ceiling (dBTP)", "number", -1.0, bounds=(-30.0, 0.0), section="Limiter"),
            _field("lookahead_ms", "Lookahead (ms)", "number", 5.0, bounds=(0.5, 30.0), section="Limiter"),
            _field("format", "Export format", "select", "wav", options=["wav", "flac"], section="Output"),
        ],
    ),
    "audio_time_pitch": (
        "Time & Pitch",
        "Independent phase-vocoder time stretch (tempo ratio) and polyphase pitch shift (semitones) preserving sample rate.",
        [
            _AUDIO_PATH,
            _field("tempo_ratio", "Tempo ratio (>1 faster, <1 slower)", "number", 1.0, bounds=(0.25, 4.0)),
            _field("pitch_semitones", "Pitch shift (semitones)", "number", 0.0, bounds=(-24.0, 24.0)),
            _field("format", "Export format", "select", "wav", options=["wav", "flac"]),
        ],
    ),
    "audio_edit_stitch": (
        "Edit, Crossfade & Loop",
        "Trim, equal-power crossfade/concatenate multiple clips or a manifest collection, apply fades and build seamless loops.",
        [
            _AUDIO_PATH,
            _field("trim_start_sec", "Trim start (s)", "number", 0.0, bounds=(0.0, 36000.0)),
            _field("trim_end_sec", "Trim end (s, 0 = full)", "number", 0.0, bounds=(0.0, 36000.0)),
            _field("crossfade_sec", "Crossfade duration (s)", "number", 0.05, bounds=(0.0, 30.0)),
            _field("loop_count", "Loop count", "integer", 1, bounds=(1, 64)),
            _field("seamless_loop", "Seamless loop fold", "boolean", False),
            _field("fade_in_sec", "Fade in (s)", "number", 0.0, bounds=(0.0, 600.0)),
            _field("fade_out_sec", "Fade out (s)", "number", 0.0, bounds=(0.0, 600.0)),
            _field("format", "Export format", "select", "wav", options=["wav", "flac"]),
        ],
    ),
    "audio_mid_side": (
        "Mid/Side & Width",
        "Adjust Mid/Side gains, stereo width and optional mono-bass crossover high-pass on the Side channel.",
        [
            _AUDIO_PATH,
            _field("mid_gain_db", "Mid gain (dB)", "number", 0.0, bounds=(-24.0, 24.0)),
            _field("side_gain_db", "Side gain (dB)", "number", 0.0, bounds=(-24.0, 24.0)),
            _field("stereo_width", "Stereo width (0 = mono, 1 = normal)", "number", 1.0, bounds=(0.0, 3.0)),
            _field("mono_bass_hz", "Mono bass crossover (Hz, 0 = off)", "number", 0.0, bounds=(0.0, 1000.0)),
            _field("output_gain_db", "Output gain (dB)", "number", 0.0, bounds=(-24.0, 24.0)),
            _field("format", "Export format", "select", "wav", options=["wav", "flac"]),
        ],
    ),
    "audio_export_bundle": (
        "Export Bundle",
        "Export one or more audio tracks or stems to WAV 16/24/32f, FLAC, MP3 or Opus with SHA-256 manifest.json and optional ZIP archive.",
        [
            _AUDIO_PATH,
            _field(
                "export_format",
                "Export format",
                "select",
                "wav_24",
                options=["wav_16", "wav_24", "wav_32f", "flac", "mp3", "opus"],
            ),
            _field("bitrate_kbps", "Bitrate (kbps, MP3/Opus)", "integer", 192, bounds=(64, 320)),
            _field("create_zip", "Create ZIP archive", "boolean", True),
            _field("bundle_name", "Bundle name", "string", "audio-bundle"),
        ],
    ),
    "daw_project_export": (
        "DAW Project Export",
        "Export separated stems, MIDI tracks and SongRegions markers to a portable .dawproject (v1.0 ZIP) or REAPER .rpp session.",
        [
            _AUDIO_PATH,
            _field("format", "DAW format", "select", "dawproject", options=["dawproject", "rpp"]),
            _field("title", "Project title", "string", "Arrietty Project"),
            _field("artist", "Artist", "string", ""),
            _field("bpm", "Tempo (BPM)", "number", 120.0, bounds=(20.0, 300.0)),
            _field("time_sig_num", "Time signature numerator", "integer", 4, bounds=(1, 16)),
            _field("time_sig_den", "Time signature denominator", "integer", 4, bounds=(1, 16)),
            _field(
                "bundle_zip",
                "Bundle REAPER ZIP",
                "boolean",
                False,
                help_text="When exporting REAPER .rpp, also create a portable .zip archive containing .rpp and media/.",
            ),
            _field(
                "midi_paths",
                "MIDI tracks (one path per line)",
                "multiline",
                "",
                help_text="Optional local .mid file paths to include alongside connected audio stems.",
            ),
            _field(
                "markers_json",
                "Markers JSON (optional)",
                "multiline",
                "",
                help_text="Optional JSON array of markers: [{\"name\": \"Chorus\", \"time_sec\": 16.0, \"color\": \"#38bdf8\"}].",
            ),
        ],
    ),
    "audio_reward_judge": (
        "Reward Judge",
        "Score one or more audio candidates with composite DSP/neural rewards (incl. TuneJury Apache-2.0 default), FAD/KID metrics and optional auto-preference JSONL export.",
        [
            _AUDIO_PATH,
            _field("prompt", "Prompt / style caption", "string", ""),
            _field("lyrics", "Lyrics (optional)", "string", ""),
            _field(
                "reward_components",
                "Reward components (comma-separated)",
                "string",
                "dsp_loudness,dsp_stereo,dsp_structure",
            ),
            _field("audiobox_chunk_seconds", "Audiobox chunk seconds (0 disables)", "number", 30.0),
            _field("eval_reward_components", "Evaluation rewards (comma-separated)", "string", ""),
            _field("allow_circular_eval", "Allow circular evaluation", "boolean", False),
            _field("allow_non_commercial_rewards", "Allow non-commercial rewards (CC-BY-NC)", "boolean", False),
            _field("emit_preference_pairs", "Export auto preference JSONL", "boolean", True),
            _field("preference_min_margin", "Min preference margin", "number", 0.05, bounds=(0.0, 2.0)),
            _field("reference_dir", "Reference audio folder for FAD/KID (optional)", "path", ""),
        ],
    ),
    "best_of_n_select": (
        "Best-of-N Select",
        "Rank multiple audio candidates via Reward Judge (batch or equal-NFE sequential verifier search), forward the winning track and optionally emit ranked preference JSONL pairs.",
        [
            _AUDIO_PATH,
            _field("prompt", "Prompt / style caption", "string", ""),
            _field("lyrics", "Lyrics (optional)", "string", ""),
            _field(
                "reward_components",
                "Reward components (comma-separated)",
                "string",
                "dsp_loudness,dsp_stereo,dsp_structure",
            ),
            _field("audiobox_chunk_seconds", "Audiobox chunk seconds (0 disables)", "number", 30.0, bounds=(0.0, 3600.0)),
            _field("eval_reward_components", "Evaluation rewards (comma-separated)", "string", ""),
            _field("allow_circular_eval", "Allow circular evaluation", "boolean", False),
            _field("allow_non_commercial_rewards", "Allow non-commercial rewards (CC-BY-NC)", "boolean", False),
            _field(
                "selection_strategy",
                "Selection strategy",
                "select",
                "batch_rank",
                options=["batch_rank", "sequential_best_of_n"],
                help_text="Batch-rank all candidates together or run sequential Best-of-N search with O(1) retention and equal-NFE accounting.",
            ),
            _field(
                "nfe_per_candidate",
                "NFE steps per candidate",
                "integer",
                16,
                bounds=(1, 4096),
                help_text="Sampling NFEs accounted per evaluated candidate in sequential search mode.",
            ),
            _field(
                "total_nfe_budget",
                "Total NFE budget (0 = auto)",
                "integer",
                0,
                bounds=(0, 65536),
                help_text="Total NFE cap across sequential evaluations; 0 budgets all supplied candidates.",
            ),
            _field(
                "verifier_fallback",
                "Graceful verifier fallback",
                "boolean",
                True,
                help_text="Retain the best verified or initial candidate if a verifier errors during sequential selection.",
            ),
            _field("emit_preference_pairs", "Export auto preference JSONL", "boolean", True),
            _field("ranked_pairs", "Emit all ranked pairs", "boolean", False),
            _field("preference_min_margin", "Min preference margin", "number", 0.05, bounds=(0.0, 2.0)),
        ],
    ),
    "graph_batch_map": (
        "Batch / Map",
        "Iterate over a folder glob or CSV/JSON manifest, executing the downstream subgraph per audio item with progress, continue-on-error and aggregated output manifest.",
        [
            _field("input_dir", "Input folder", "path", "", help_text="Local directory to scan for audio files."),
            _field("glob_pattern", "File glob pattern(s)", "string", DEFAULT_BATCH_GLOB),
            _field("recursive", "Scan subfolders recursively", "boolean", False),
            _field("manifest_path", "Manifest file (.csv or .json)", "path", ""),
            _field("max_items", "Max items", "integer", 64, bounds=(1, MAX_BATCH_ITEMS)),
            _field("continue_on_error", "Continue on item error", "boolean", True),
            _field("sort_order", "Sort order", "select", "name", options=["name", "mtime"]),
        ],
    ),
    "graph_if_switch": (
        "If / Switch",
        "Deterministically route audio to True or False branch based on duration, LUFS, channels, sample rate, BPM or explicit selector; unselected branches are skipped without side effects.",
        [
            _AUDIO_PATH,
            _field("metric", "Condition metric", "select", "duration_sec", options=list(SWITCH_METRICS)),
            _field("operator", "Comparison", "select", ">=", options=list(SWITCH_OPERATORS)),
            _field("threshold", "Threshold", "number", 10.0, bounds=(-120.0, 1000000.0)),
            _field("selector_value", "Manual selector", "select", "true", options=["true", "false"],
                   help_text="Used when Condition metric is set to 'selector'."),
        ],
    ),
}

_SUMMARY_FIELDS_OVERRIDE = {
    "audio_stem_mixer": ["peak_limit_dbtp", "format"],
    "audio_eq": ["low_gain_db", "high_gain_db", "output_gain_db"],
    "audio_dynamics": ["threshold_db", "ratio", "peak_limit_dbtp"],
    "audio_time_pitch": ["tempo_ratio", "pitch_semitones"],
    "audio_edit_stitch": ["crossfade_sec", "loop_count", "seamless_loop"],
    "audio_mid_side": ["stereo_width", "mono_bass_hz"],
    "audio_export_bundle": ["export_format", "create_zip", "bundle_name"],
    "daw_project_export": ["format", "bpm", "title"],
    "audio_reward_judge": ["reward_components", "emit_preference_pairs"],
    "best_of_n_select": ["reward_components", "ranked_pairs"],
    "graph_batch_map": ["glob_pattern", "max_items", "continue_on_error"],
    "graph_if_switch": ["metric", "operator", "threshold"],
}


def utility_node_definitions():
    definitions = {}
    audio = {"key": "audio", "label": "audio", "kind": "audio", "required": False}
    collection = {"key": "annotation", "label": "audio collection / manifest", "kind": "music_annotation",
                  "required": False}
    for node_type in AUDIO_UTILITY_TYPES:
        title, description, fields = _SPEC[node_type]
        inputs = [audio, collection]
        if node_type == "audio_source":
            inputs = []
        elif node_type in {"audio_dataset_manifest", "graph_batch_map"}:
            inputs = [collection]
        elif node_type == "audio_stem_mixer":
            inputs = [
                *[{"key": stem, "label": _bus_label(stem), "kind": "audio", "required": False} for stem in STEM_PORT_NAMES],
                {"key": "audio", "label": "Extra Audio", "kind": "audio", "required": False, "multi": True},
            ]
        elif node_type in MULTI_INPUT_AUDIO_UTILITY_TYPES:
            inputs = [{"key": "audio", "label": "audio", "kind": "audio", "required": False, "multi": True}, collection]
        outputs = [collection]
        if node_type == "graph_if_switch":
            outputs = [
                {"key": "true_branch", "label": "True branch", "kind": "audio"},
                {"key": "false_branch", "label": "False branch", "kind": "audio"},
                collection,
            ]
        elif node_type not in {"audio_slicer", "audio_dataset_manifest"}:
            outputs = [audio, collection]
        category = "control" if node_type in {"graph_batch_map", "graph_if_switch"} else "data"
        definitions[node_type] = {
            "type": node_type, "title": title, "description": description, "category": category,
            "role": "evaluation_sink", "singleton": False,
            "canvas": DEFAULT_NODE_POSITIONS["evaluation_run"],
            "inputs": inputs, "outputs": outputs, "fields": fields,
            "summary_fields": _SUMMARY_FIELDS_OVERRIDE.get(node_type, [field["key"] for field in fields[:2]]),
        }
    return definitions
