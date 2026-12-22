from __future__ import annotations

from pathlib import Path
import pathlib


class _GraphDefaults(dict):
    """Graph field defaults, with a convention for per-backend paths.

    A backend's checkpoint and vendor defaults follow a naming convention, so
    enumerating them here would mean editing this file for every new backend. An
    explicit entry always wins - several existing backends deliberately point at
    the checkpoints PARENT, or at a directory whose name differs from the backend
    id (`stable-audio-open`, `musicgen-style`), and those stay declared.
    """

    def __init__(self, values: dict[str, str], root: pathlib.Path):
        super().__init__(values)
        self._root = root

    def _derive(self, key: str) -> str | None:
        if key.endswith("_checkpoints"):
            name = key[: -len("_checkpoints")]
            return str((self._root / "checkpoints" / name).resolve())
        if key.endswith("_vendor"):
            name = key[: -len("_vendor")]
            return str((self._root / "vendor" / name).resolve())
        return None

    def __missing__(self, key: str) -> str:
        derived = self._derive(key)
        if derived is None:
            raise KeyError(key)
        return derived

    def get(self, key, default=None):  # type: ignore[override]
        if super().__contains__(key):
            return super().__getitem__(key)
        derived = self._derive(key)
        return derived if derived is not None else default


def _default_dataset_manifest(root: Path) -> Path:
    """Return the checked-in example manifest, whether or not it exists yet."""
    return (root / "datasets" / "example-manifest.csv").resolve()


def _default_paths(root: Path) -> dict[str, str]:
    ace_vendor = str((root / "vendor" / "ACE-Step-1.5").resolve())
    songgeneration_vendor = str((root / "vendor" / "SongGeneration").resolve())
    diffrhythm2_vendor = str((root / "vendor" / "DiffRhythm2").resolve())
    heartlib_vendor = str((root / "vendor" / "heartlib").resolve())
    shao_vendor = str((root / "vendor" / "Shao").resolve())
    stable_audio3_vendor = str((root / "vendor" / "stable-audio-3").resolve())
    yue_vendor = str((root / "vendor" / "YuE").resolve())
    yue2_vendor = str((root / "vendor" / "YuE2").resolve())
    muse_vendor = str((root / "vendor" / "Muse").resolve())
    mucodec_vendor = str((root / "vendor" / "MuCodec").resolve())
    songgen_vendor = str((root / "vendor" / "SongGen").resolve())
    openmusic_vendor = str((root / "vendor" / "OpenMusic").resolve())
    mustango_vendor = str((root / "vendor" / "Mustango").resolve())
    fluxmusic_vendor = str((root / "vendor" / "FluxMusic").resolve())
    tango_vendor = str((root / "vendor" / "Tango").resolve())
    audiocraft_vendor = str((root / "vendor" / "AudioCraft").resolve())
    # These Git tree names retain upstream capitalization, unlike their backend IDs.
    gansynth_vendor = str((root / "vendor" / "GANSynth").resolve())
    jukebox_vendor = str((root / "vendor" / "Jukebox").resolve())
    nsynth_vendor = str((root / "vendor" / "NSynth").resolve())
    # Declared because the directory is CamelCase and the derived name is not.
    # On a case-insensitive filesystem the convention happens to work; on Linux it
    # does not, and the vendored tree is what the loader imports from.
    themetransformer_vendor = str((root / "vendor" / "ThemeTransformer").resolve())
    # Text2Score has no vendored tree of its own - its repository carries no licence.
    # It builds on NotaGen, which is MIT and already vendored.
    text2score_vendor = str((root / "vendor" / "NotaGen").resolve())
    sonicmaster_vendor = str((root / "vendor" / "SonicMaster").resolve())
    orpheus_vendor = str((root / "vendor" / "Orpheus").resolve())
    giantmusic_vendor = str((root / "vendor" / "GiantMusicTransformer").resolve())
    llambada_vendor = str((root / "vendor" / "Llambada").resolve())
    songcomposer_vendor = str((root / "vendor" / "SongComposer").resolve())
    songecho_vendor = str((root / "vendor" / "SongEcho").resolve())
    tangoflux_vendor = str((root / "vendor" / "TangoFlux").resolve())
    lumina_t2music_vendor = str((root / "vendor" / "LuminaT2X").resolve())
    audiox_vendor = str((root / "vendor" / "AudioX").resolve())
    mlp_singer_vendor = str((root / "vendor" / "MLPSinger").resolve())
    ddsp_svc_vendor = str((root / "vendor" / "DDSPSVC").resolve())
    composers_assistant_vendor = str((root / "vendor" / "ComposersAssistant").resolve())
    stylesinger_vendor = str((root / "vendor" / "StyleSinger").resolve())
    anyaccomp_vendor = str((root / "vendor" / "AnyAccomp").resolve())
    yingmusic_singer_vendor = str((root / "vendor" / "YingMusicSinger").resolve())
    yingmusic_singer_v1_vendor = str((root / "vendor" / "YingMusicSingerV1").resolve())
    ddsp_timbre_vendor = str((root / "vendor" / "DDSP").resolve())
    midi_ddsp_vendor = str((root / "vendor" / "MIDIDDSP").resolve())
    ddsp_piano_vendor = str((root / "vendor" / "DDSPPiano").resolve())
    prompt_singer_vendor = str((root / "vendor" / "PromptSinger").resolve())
    musecoco_vendor = str((root / "vendor" / "MuseCoco").resolve())
    musegran_vendor = str((root / "vendor" / "MuseGran").resolve())
    seedvc_vendor = str((root / "vendor" / "SeedVC").resolve())
    vampnet_vendor = str((root / "vendor" / "VampNet").resolve())
    rift_svc_vendor = str((root / "vendor" / "RIFTSVC").resolve())
    hq_svc_vendor = str((root / "vendor" / "HQSVC").resolve())
    samoye_svc_vendor = str((root / "vendor" / "SaMoyeSVC").resolve())
    freesvc_vendor = str((root / "vendor" / "FreeSVC").resolve())
    fish_diffusion_vendor = str((root / "vendor" / "FishDiffusion").resolve())
    rvc_vendor = str((root / "vendor" / "RVC").resolve())
    nnsvs_vendor = str((root / "vendor" / "NNSVS").resolve())
    magenta_rnn_vendor = str((root / "vendor" / "MagentaRNN").resolve())
    music_transformer_vendor = str((root / "vendor" / "MusicTransformer").resolve())
    arranger_vendor = str((root / "vendor" / "Arranger").resolve())
    musicvae_vendor = str((root / "vendor" / "MusicVAE").resolve())
    ming_omni_tts_vendor = str((root / "vendor" / "MingOmniTTS").resolve())
    tcsinger_vendor = str((root / "vendor" / "TCSinger").resolve())
    espnet_svs_vendor = str((root / "vendor" / "ESPnetSVS").resolve())
    diffrhythm_vendor = str((root / "vendor" / "DiffRhythm").resolve())
    stable_audio_open_vendor = str((root / "vendor" / "stable-audio-tools").resolve())
    musecontrollite_vendor = str((root / "vendor" / "MuseControlLite").resolve())
    versband_vendor = str((root / "vendor" / "VersBand").resolve())
    notagen_vendor = str((root / "vendor" / "NotaGen").resolve())
    musicldm_vendor = str((root / "vendor" / "MusicLDM").resolve())
    yue_tokenizer = str((root / "vendor" / "YuE" / "inference" / "mm_tokenizer_v0.2_hf" / "tokenizer.model").resolve())
    dataset_manifest = str(_default_dataset_manifest(root))
    ace_root = (root / "checkpoints").resolve()
    song_root = (root / "checkpoints" / "songbloom").resolve()
    songgeneration_root = (root / "checkpoints" / "songgeneration").resolve()
    # diffrhythm2 and yue resolve their checkpoint via expected_variant_dir(checkpoints_dir
    # / variant-subdir), so the configured dir must be the PARENT (files live under
    # checkpoints/diffrhythm2 and checkpoints/yue_base respectively).
    diffrhythm2_root = (root / "checkpoints").resolve()
    heartlib_root = (root / "checkpoints" / "heartlib").resolve()
    mulacover_root = (root / "checkpoints" / "mulacover").resolve()
    shao_root = (root / "checkpoints").resolve()
    stable_audio3_root = (root / "checkpoints" / "stable-audio-3").resolve()
    yue_root = (root / "checkpoints").resolve()
    ace_checkpoints = ace_root
    song_checkpoints = song_root
    return _GraphDefaults({
        "ace_vendor": ace_vendor,
        "songgeneration_vendor": songgeneration_vendor,
        "diffrhythm2_vendor": diffrhythm2_vendor,
        "heartlib_vendor": heartlib_vendor,
        "shao_vendor": shao_vendor,
        "stable_audio3_vendor": stable_audio3_vendor,
        "yue_vendor": yue_vendor,
        "yue2_vendor": yue2_vendor,
        "yue2_cache": str((root / "checkpoints" / "yue2" / ".hf-cache").resolve()),
        "muse_vendor": muse_vendor,
        "mucodec_vendor": mucodec_vendor,
        "songgen_vendor": songgen_vendor,
        "openmusic_vendor": openmusic_vendor,
        "mustango_vendor": mustango_vendor,
        "fluxmusic_vendor": fluxmusic_vendor,
        "tango_vendor": tango_vendor,
        "tango2_vendor": tango_vendor,
        "audiocraft_vendor": audiocraft_vendor,
        "gansynth_vendor": gansynth_vendor,
        "jukebox_vendor": jukebox_vendor,
        "nsynth_vendor": nsynth_vendor,
        "themetransformer_vendor": themetransformer_vendor,
        "text2score_vendor": text2score_vendor,
        "sonicmaster_vendor": sonicmaster_vendor,
        "orpheus_vendor": orpheus_vendor,
        "giantmusic_vendor": giantmusic_vendor,
        "llambada_vendor": llambada_vendor,
        "songcomposer_vendor": songcomposer_vendor,
        "songecho_vendor": songecho_vendor,
        "tangoflux_vendor": tangoflux_vendor,
        "lumina_t2music_vendor": lumina_t2music_vendor,
        "lumina_t2music_checkpoints": str((root / "checkpoints").resolve()),
        "audiox_vendor": audiox_vendor,
        "audiox_checkpoints": str((root / "checkpoints" / "audiox").resolve()),
        "mlp_singer_vendor": mlp_singer_vendor,
        "ddsp_svc_vendor": ddsp_svc_vendor,
        "composers_assistant_vendor": composers_assistant_vendor,
        "stylesinger_vendor": stylesinger_vendor,
        "anyaccomp_vendor": anyaccomp_vendor,
        "yingmusic_singer_vendor": yingmusic_singer_vendor,
        "yingmusic_singer_v1_vendor": yingmusic_singer_v1_vendor,
        "ddsp_timbre_vendor": ddsp_timbre_vendor,
        "midi_ddsp_vendor": midi_ddsp_vendor,
        "ddsp_piano_vendor": ddsp_piano_vendor,
        "prompt_singer_vendor": prompt_singer_vendor,
        "musecoco_vendor": musecoco_vendor,
        "musegran_vendor": musegran_vendor,
        "seedvc_vendor": seedvc_vendor,
        "vampnet_vendor": vampnet_vendor,
        "rift_svc_vendor": rift_svc_vendor,
        "hq_svc_vendor": hq_svc_vendor,
        "samoye_svc_vendor": samoye_svc_vendor,
        "freesvc_vendor": freesvc_vendor,
        "fish_diffusion_vendor": fish_diffusion_vendor,
        "rvc_vendor": rvc_vendor,
        "nnsvs_vendor": nnsvs_vendor,
        "magenta_rnn_vendor": magenta_rnn_vendor,
        "music_transformer_vendor": music_transformer_vendor,
        "arranger_vendor": arranger_vendor,
        "musicvae_vendor": musicvae_vendor,
        "ming_omni_tts_vendor": ming_omni_tts_vendor,
        "tcsinger_vendor": tcsinger_vendor,
        "espnet_svs_vendor": espnet_svs_vendor,
        "diffrhythm_vendor": diffrhythm_vendor,
        "stable_audio_open_vendor": stable_audio_open_vendor,
        "musecontrollite_vendor": musecontrollite_vendor,
        "versband_vendor": versband_vendor,
        "notagen_vendor": notagen_vendor,
        "musicldm_vendor": musicldm_vendor,
        "yue_tokenizer": yue_tokenizer,
        "dataset_manifest": dataset_manifest,
        "acestep_checkpoints": str(ace_checkpoints),
        "songbloom_checkpoints": str(song_checkpoints),
        "songgeneration_checkpoints": str(songgeneration_root),
        "diffrhythm2_checkpoints": str(diffrhythm2_root),
        "heartlib_checkpoints": str(heartlib_root),
        "mulacover_checkpoints": str(mulacover_root),
        "heartlib_bridge": str(heartlib_root / "bridge_conv" / "bridge.pt"),
        "shao_checkpoints": str(shao_root),
        "stable_audio3_checkpoints": str(stable_audio3_root),
        "yue_checkpoints": str(yue_root),
        "yue2_checkpoints": str((root / "checkpoints" / "yue2").resolve()),
        "muse_checkpoints": str((root / "checkpoints" / "muse").resolve()),
        "musicgen_checkpoints": str((root / "checkpoints" / "musicgen").resolve()),
        "songgen_checkpoints": str((root / "checkpoints" / "songgen").resolve()),
        "openmusic_checkpoints": str((root / "checkpoints" / "openmusic").resolve()),
        "mustango_checkpoints": str((root / "checkpoints" / "mustango").resolve()),
        "fluxmusic_checkpoints": str((root / "checkpoints" / "fluxmusic").resolve()),
        "audioldm_checkpoints": str((root / "checkpoints" / "audioldm").resolve()),
        "audioldm2_checkpoints": str((root / "checkpoints" / "audioldm2").resolve()),
        "tango_checkpoints": str((root / "checkpoints" / "tango").resolve()),
        "tango2_checkpoints": str((root / "checkpoints" / "tango2").resolve()),
        "jasco_checkpoints": str((root / "checkpoints" / "jasco").resolve()),
        "magnet_checkpoints": str((root / "checkpoints" / "magnet").resolve()),
        "musicgen_style_checkpoints": str((root / "checkpoints" / "musicgen-style").resolve()),
        "diffrhythm_checkpoints": str((root / "checkpoints" / "diffrhythm").resolve()),
        "stable_audio_open_checkpoints": str((root / "checkpoints" / "stable-audio-open").resolve()),
        "musecontrollite_checkpoints": str((root / "checkpoints" / "musecontrollite").resolve()),
        "versband_checkpoints": str((root / "checkpoints" / "versband").resolve()),
        "notagen_checkpoints": str((root / "checkpoints" / "notagen").resolve()),
        "musicldm_checkpoints": str((root / "checkpoints" / "musicldm").resolve()),
        "midi_llm_checkpoints": str((root / "checkpoints" / "midi_llm").resolve()),
        "mupt_checkpoints": str((root / "checkpoints" / "mupt").resolve()),
        "output_dir": str((root / "output" / "node-graph-run").resolve()),
    }, root)
