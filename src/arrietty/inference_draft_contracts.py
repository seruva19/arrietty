"""Exact expected input errors for intentionally parameterized inference examples."""

PARAMETERIZED_INFERENCE_CONTRACTS = {
    "ezaudio": r"\AEzAudio inpainting requires init_audio, edit_start and edit_end together\Z",
    "lada_band": r"generation requires exactly one of vocal_path and vocal_tokens_path",
    "vidmuse": r"requires vidmuse\.video_path",
    "yingmusic_singer": r"needs yingmusic_singer\.melody_path and target_text",
    "yingmusic_singer_v1": r"needs yingmusic_singer_v1\.melody_path and target_text",
    "versband": r"^VersBand generation requires an existing Reference Vocal Audio path \(eval\.reference_audio or versband\.reference_audio_path\): None$",
}
