from __future__ import annotations

import logging
import hashlib
import os
import stat
from pathlib import Path
from typing import Any, Callable
from huggingface_hub import hf_hub_download, snapshot_download
from arrietty.config_base import ConfigError
from arrietty.checkpoint_songbloom import download_songbloom_checkpoints
from arrietty.checkpoint_funmusic import download_funmusic_checkpoints
from arrietty.checkpoint_catalog import *  # noqa: F403 - stable checkpoint facade
from arrietty.assets.musicgen import (
    download_musicgen_snapshot, missing_musicgen_snapshot, verify_musicgen_snapshot,
)
from arrietty.assets.audiogen import download_audiogen_assets, missing_audiogen_assets
from arrietty.assets.musicgen_style import (
    download_musicgen_style_assets, missing_musicgen_style_assets,
)
from arrietty.assets.songgeneration import (
    missing_songgeneration_inventory,
    publish_songgeneration_assets,
)
from arrietty.assets.diffsinger import publish_diffsinger_assets, verify_diffsinger_assets
from arrietty.diffsinger_source import managed_source_dir, publish_diffsinger_source, verify_diffsinger_source
from arrietty.configs.diffsinger import DIFFSINGER_ASSET_FILENAMES, managed_diffsinger_assets


def verify_musicgen_stereo_checkpoint(variant_dir: Path, model_variant: str) -> None:
    """Compatibility entry point; validate every declared MusicGen variant exactly."""
    verify_musicgen_snapshot(variant_dir, model_variant)


def _valid_diffrhythm2_file(path: Path, filename: str) -> bool:
    size, expected = DIFFRHYTHM2_FILE_PINS[filename]
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected

YUE_STAGE1_REVISIONS = {
    "m-a-p/YuE-s1-7B-anneal-en-cot": "454c20e1748888800f8e4b3da45125f55482d967",
    "m-a-p/YuE-s1-7B-anneal-en-icl": "024ea105533fdd99f8a67ee75abce61c7b813938",
    "m-a-p/YuE-s1-7B-anneal-jp-kr-cot": "9dd546b94b2316c0b994176c98c831d74f66a425",
    "m-a-p/YuE-s1-7B-anneal-jp-kr-icl": "2e34fc94fa01e02b1d3d6f687ac9ac88ebaa9a74",
    "m-a-p/YuE-s1-7B-anneal-zh-cot": "46b16f41821b3cab5af17146e703a61c3db1af66",
    "m-a-p/YuE-s1-7B-anneal-zh-icl": "e631706ec784e48ba646f0fdfc3d4d7fc1fa6d72",
}
YUE_STAGE2_REVISION = "9dfa90b7013f6b5e7eb5eb2991620dca33058a0e"
YUE_XCODEC_REVISION = "fe781a67815ab47b4a3a5fce1e8d0a692da7e4e5"
YUE2_MODEL_REVISION = "1a96eca688d6ae5d7f0feb88573fec89920fcd19"
YUE2_VAE_REVISION = "95535e72a97bc0f09b8ada125d26b4009428c0e8"
from arrietty.assets.openmusic import download_openmusic_checkpoints, missing_openmusic_checkpoints
from arrietty.assets.mustango import download_mustango_checkpoints, missing_mustango_checkpoints
from arrietty.assets.fluxmusic import download_fluxmusic_checkpoints, missing_fluxmusic_checkpoints
from arrietty.assets.audio_diffusion import download_audio_diffusion_checkpoints, missing_audio_diffusion_checkpoints
from arrietty.assets.audioldm2 import download_audioldm2_assets, missing_audioldm2_assets
from arrietty.assets.audiocraft import download_audiocraft_checkpoints, missing_audiocraft_checkpoints
from arrietty.assets.diffrhythm import (
    download_diffrhythm_checkpoints,
    download_diffrhythm_g2p,
    download_diffrhythm_muq,
    missing_diffrhythm_checkpoints,
    missing_diffrhythm_g2p,
    missing_diffrhythm_muq,
)
from arrietty.assets.stable_audio_open import download_stable_audio_open_checkpoints, missing_stable_audio_open_checkpoints
from arrietty.assets.midi_llm import download_midi_llm_checkpoints, missing_midi_llm_checkpoints
from arrietty.assets.heartlib import download_heartlib_assets, missing_heartlib_assets
from arrietty.assets.espnet_svs import (
    download_espnet_svs_checkpoints,
    missing_espnet_svs_checkpoints,
)
from arrietty.assets.tcsinger import (
    download_tcsinger_checkpoints,
    missing_tcsinger_checkpoints,
)
from arrietty.assets.ming_omni_tts import (
    download_ming_omni_tts_checkpoints,
    missing_ming_omni_tts_checkpoints,
)
from arrietty.assets.musicvae import (
    download_musicvae_checkpoints,
    missing_musicvae_checkpoints,
)
from arrietty.assets.arranger import (
    download_arranger_checkpoints,
    missing_arranger_checkpoints,
)
from arrietty.assets.musika import (
    download_musika_checkpoints,
    missing_musika_checkpoints,
)
from arrietty.assets.nnsvs import (
    download_nnsvs_checkpoints,
    missing_nnsvs_checkpoints,
)
from arrietty.assets.magenta_rnn import (
    download_magenta_rnn_checkpoints,
    missing_magenta_rnn_checkpoints,
)
from arrietty.assets.notochord import download_notochord_checkpoints, missing_notochord_checkpoints
from arrietty.assets.aria import download_aria_checkpoints, missing_aria_checkpoints
from arrietty.assets.moonbeam import download_moonbeam_checkpoints, missing_moonbeam_checkpoints
from arrietty.assets.music_transformer import (
    download_music_transformer_checkpoints,
    missing_music_transformer_checkpoints,
)
from arrietty.assets.gansynth import download_gansynth_checkpoints, missing_gansynth_checkpoints
from arrietty.assets.nsynth import download_nsynth_checkpoints, missing_nsynth_checkpoints
from arrietty.assets.jukebox import download_jukebox_checkpoints, missing_jukebox_checkpoints
from arrietty.assets.rvc import (
    download_rvc_checkpoints,
    missing_rvc_checkpoints,
)
from arrietty.assets.fish_diffusion import (
    download_fish_diffusion_checkpoints,
    missing_fish_diffusion_checkpoints,
)
from arrietty.assets.freesvc import (
    download_freesvc_checkpoints,
    missing_freesvc_checkpoints,
)
from arrietty.assets.samoye_svc import (
    download_samoye_svc_checkpoints,
    missing_samoye_svc_checkpoints,
)
from arrietty.assets.hq_svc import (
    download_hq_svc_checkpoints,
    missing_hq_svc_checkpoints,
)
from arrietty.assets.rift_svc import (
    download_rift_svc_checkpoints,
    missing_rift_svc_checkpoints,
)
from arrietty.assets.rave import (
    download_rave_checkpoints,
    missing_rave_checkpoints,
)
from arrietty.assets.m2ugen import (
    download_m2ugen_checkpoints,
    missing_m2ugen_checkpoints,
)
from arrietty.assets.musecoco import (
    download_musecoco_checkpoints,
    missing_musecoco_checkpoints,
)
from arrietty.assets.prompt_singer import (
    download_prompt_singer_checkpoints,
    missing_prompt_singer_checkpoints,
)
from arrietty.assets.ddsp_piano import (
    download_ddsp_piano_checkpoints,
    missing_ddsp_piano_checkpoints,
)
from arrietty.assets.midi_ddsp import (
    download_midi_ddsp_checkpoints,
    missing_midi_ddsp_checkpoints,
)
from arrietty.assets.ddsp_timbre import (
    download_ddsp_timbre_checkpoints,
    missing_ddsp_timbre_checkpoints,
)
from arrietty.assets.yingmusic_singer_v1 import (
    download_yingmusic_singer_v1_checkpoints,
    missing_yingmusic_singer_v1_checkpoints,
)
from arrietty.assets.yingmusic_singer import (
    download_yingmusic_singer_checkpoints,
    missing_yingmusic_singer_checkpoints,
)
from arrietty.assets.anyaccomp import (
    download_anyaccomp_checkpoints,
    missing_anyaccomp_checkpoints,
)
from arrietty.assets.lada_band import download_lada_band_checkpoints, missing_lada_band_checkpoints
from arrietty.assets.musicon_gen import download_musicon_gen_checkpoints, missing_musicon_gen_checkpoints
from arrietty.assets.stylesinger import (
    download_stylesinger_checkpoints,
    missing_stylesinger_checkpoints,
)
from arrietty.assets.composers_assistant import (
    download_composers_assistant_checkpoints,
    missing_composers_assistant_checkpoints,
)
from arrietty.assets.ddsp_svc import (
    download_ddsp_svc_checkpoints,
    missing_ddsp_svc_checkpoints,
)
from arrietty.assets.mlp_singer import (
    download_mlp_singer_checkpoints,
    missing_mlp_singer_checkpoints,
)
from arrietty.assets.tangoflux import (
    download_tangoflux_checkpoints,
    missing_tangoflux_checkpoints,
)
from arrietty.assets.lumina_t2music import (
    download_lumina_t2music_checkpoints,
    missing_lumina_t2music_checkpoints,
)
from arrietty.assets.songecho import (
    download_songecho_checkpoints,
    missing_songecho_checkpoints,
)
from arrietty.assets.songcomposer import (
    download_songcomposer_checkpoints,
    missing_songcomposer_checkpoints,
)
from arrietty.assets.llambada import (
    download_llambada_checkpoints,
    missing_llambada_checkpoints,
)
from arrietty.assets.chatmusician import (
    download_chatmusician_checkpoints,
    missing_chatmusician_checkpoints,
)
from arrietty.assets.giantmusic import (
    download_giantmusic_checkpoints,
    missing_giantmusic_checkpoints,
)
from arrietty.assets.orpheus import (
    download_orpheus_checkpoints,
    missing_orpheus_checkpoints,
)
from arrietty.assets.sonicmaster import (
    download_sonicmaster_checkpoints,
    missing_sonicmaster_checkpoints,
)
from arrietty.assets.text2score import (
    download_text2score_checkpoints,
    missing_text2score_checkpoints,
)
from arrietty.assets.melodyt5 import (
    download_melodyt5_checkpoints,
    missing_melodyt5_checkpoints,
)
from arrietty.assets.themetransformer import (
    download_themetransformer_checkpoints,
    missing_themetransformer_checkpoints,
)
from arrietty.assets.tunesformer import (
    download_tunesformer_checkpoints,
    missing_tunesformer_checkpoints,
)
from arrietty.assets.textune import (
    download_textune_checkpoints,
    missing_textune_checkpoints,
)
from arrietty.assets.seedvc import (
    download_seedvc_checkpoints,
    missing_seedvc_checkpoints,
)
from arrietty.assets.coconet import (
    download_coconet_checkpoints,
    missing_coconet_checkpoints,
)
from arrietty.assets.vampnet import (
    download_vampnet_checkpoints,
    missing_vampnet_checkpoints,
)
from arrietty.assets.spectrogram_diffusion import (
    download_spectrogram_diffusion_checkpoints,
    missing_spectrogram_diffusion_checkpoints,
)
from arrietty.assets.dance_diffusion import (
    download_dance_diffusion_checkpoints,
    missing_dance_diffusion_checkpoints,
)
from arrietty.assets.anticipatory import (
    download_anticipatory_checkpoints,
    missing_anticipatory_checkpoints,
)
from arrietty.assets.pop2piano import (
    download_pop2piano_checkpoints,
    missing_pop2piano_checkpoints,
)
from arrietty.assets.riffusion import (
    download_riffusion_checkpoints,
    missing_riffusion_checkpoints,
)
from arrietty.assets.musemorphose import (
    download_musemorphose_checkpoints,
    missing_musemorphose_checkpoints,
)
from arrietty.assets.mupt import download_mupt_checkpoints, missing_mupt_checkpoints
from arrietty.assets.notagen import download_notagen_checkpoints, missing_notagen_checkpoints
from arrietty.assets.musicldm import download_musicldm_checkpoints, missing_musicldm_checkpoints
from arrietty.assets.versband import download_versband_checkpoints, missing_versband_checkpoints
from arrietty.assets.vidmuse import download_vidmuse_checkpoints, missing_vidmuse_checkpoints
from arrietty.checkpoint_paths import expected_variant_dir, yue_model_repo
from arrietty.checkpoint_yue2 import missing_yue2_snapshot
from arrietty.checkpoint_songgen import missing_songgen_snapshot
from arrietty.assets.native_symbolic import (
    download_phraseldm_checkpoints,
    download_rule_guided_music_checkpoints,
)
_log = logging.getLogger(__name__)

_SONGGENERATION_RUNTIME_REVISION = "cc258cc694a63114c61684cc26d0583b8ad777d0"
_SONGGENERATION_RUNTIME_DATA = (
    "ckpt/**",
    "third_party/Qwen2-7B/**",
    "third_party/demucs/ckpt/**",
)


def _songgeneration_runtime_complete(root: Path) -> bool:
    required = (
        "ckpt/model_1rvq", "ckpt/model_septoken",
        "third_party/Qwen2-7B/tokenizer.json",
        "third_party/demucs/ckpt/htdemucs.yaml",
        "third_party/demucs/ckpt/htdemucs.pth",
    )
    return all((root / relative).exists() for relative in required)


def auto_download_supported(backend: str) -> bool:
    return backend not in AUTO_DOWNLOAD_UNSUPPORTED_BACKENDS
def missing_checkpoints(
    checkpoints_dir: Path,
    model_variant: str,
    *,
    backend: str = "acestep",
    config: Any | None = None,
) -> list[str]:
    if backend == "mulacover":
        from arrietty.assets.mulacover import missing_mulacover_assets

        return missing_mulacover_assets(checkpoints_dir)
    if backend == "diffsinger":
        managed = managed_diffsinger_assets(checkpoints_dir)
        section = getattr(config, "diffsinger", None)
        configured = {
            key: Path(getattr(section, key)) if section is not None and getattr(section, key, None) is not None else path
            for key, path in managed.items()
        }
        managed_keys = [key for key, path in configured.items() if path == managed[key]]
        explicit_missing = [key for key, path in configured.items() if path != managed[key] and not path.is_file()]
        source = Path(getattr(section, "source_dir")) if section is not None else managed_source_dir(checkpoints_dir)
        if source == managed_source_dir(checkpoints_dir):
            try:
                verify_diffsinger_source(source)
            except (OSError, RuntimeError, ValueError) as exc:
                explicit_missing.append(f"pinned DiffSinger source: {exc}")
        elif not source.is_dir():
            explicit_missing.append("source_dir")
        if explicit_missing:
            return explicit_missing
        if managed_keys:
            root = next(iter(managed.values())).parent
            if not root.exists():
                return [DIFFSINGER_ASSET_FILENAMES[key] for key in managed_keys]
            try:
                verify_diffsinger_assets(root)
            except (OSError, RuntimeError, ValueError) as exc:
                return [f"pinned DiffSinger assets: {exc}"]
        return []
    if backend == "folkrnn":
        return []  # Explicit component paths are checked by config validation.
    if backend == "tria":
        from arrietty.assets.tria import missing_tria_assets

        if config is not None and not config.trainer.auto_download_checkpoints:
            return []
        section = getattr(config, "tria", None)
        return missing_tria_assets(
            checkpoints_dir / model_variant,
            model_variant=model_variant,
            source_dir=getattr(section, "source_dir", None),
            checkpoint_path=getattr(section, "checkpoint_path", None),
            dac_path=getattr(section, "dac_path", None),
        )
    if backend == "deepafx_st":
        from arrietty.assets.deepafx import CHECKPOINT_NAME, MANIFEST_NAME, missing_deepafx_assets
        from arrietty.configs.deepafx_st import VARIANT

        if model_variant != VARIANT:
            return [f"unsupported variant: {model_variant}"]
        if config is not None and not config.trainer.auto_download_checkpoints:
            # Expert-managed layouts are verified by the native consumer, which
            # accepts explicit paths outside the canonical automatic root.
            return []
        section = getattr(config, "deepafx_st", None)
        return missing_deepafx_assets(
            checkpoints_dir,
            source_path=getattr(section, "source_path", checkpoints_dir / "source"),
            checkpoint_path=getattr(section, "checkpoint_path", checkpoints_dir / CHECKPOINT_NAME),
            asset_manifest=getattr(section, "asset_manifest", checkpoints_dir / MANIFEST_NAME),
        )
    if backend == "ultimate_drums":
        from arrietty.assets.ultimate_drums import missing_ultimate_drums_assets

        section = getattr(config, "ultimate_drums", None)
        return missing_ultimate_drums_assets(
            checkpoints_dir,
            source_dir=getattr(section, "source_dir", None),
            checkpoint_path=getattr(section, "checkpoint_path", None),
        )
    if backend == "songbloom":
        from arrietty.assets.songbloom_pos import find_pos_model

        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing: list[str] = []
        if not (variant_dir / f"{model_variant}.yaml").is_file():
            missing.append(f"{model_variant}.yaml")
        if not (variant_dir / f"{model_variant}.pt").is_file():
            missing.append(f"{model_variant}.pt")
        for filename in SONGBLOOM_SHARED_FILES:
            if not (variant_dir / filename).is_file():
                missing.append(filename)
        section = getattr(config, "songbloom", None)
        if find_pos_model(checkpoints_dir, getattr(section, "pos_model_path", None)) is None:
            missing.append("SongBloom English POS model")
        return missing
    if backend == "openmusic":
        return missing_openmusic_checkpoints(checkpoints_dir)
    if backend == "mustango":
        return missing_mustango_checkpoints(checkpoints_dir, model_variant)
    if backend == "fluxmusic":
        return missing_fluxmusic_checkpoints(checkpoints_dir, model_variant)
    if backend == "audioldm2":
        return missing_audioldm2_assets(checkpoints_dir, model_variant)
    if backend in {"audioldm", "tango", "tango2"}:
        return missing_audio_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "audiogen":
        return missing_audiogen_assets(checkpoints_dir / model_variant)
    if backend == "musicgen_style":
        return missing_musicgen_style_assets(checkpoints_dir / model_variant)
    if backend == "magnet":
        from arrietty.assets.magnet import missing_magnet_assets
        return missing_magnet_assets(checkpoints_dir / model_variant, model_variant)
    if backend == "jasco":
        return missing_audiocraft_checkpoints(checkpoints_dir, model_variant)
    if backend == "diffrhythm":
        return missing_diffrhythm_checkpoints(checkpoints_dir, model_variant)
    if backend == "stable_audio_open":
        return missing_stable_audio_open_checkpoints(checkpoints_dir)
    if backend == "musecontrollite":
        return []
    if backend == "notagen":
        return missing_notagen_checkpoints(checkpoints_dir, model_variant)
    if backend == "midi_llm":
        return missing_midi_llm_checkpoints(checkpoints_dir, model_variant)
    if backend == "midigpt":
        from arrietty.assets.midigpt import missing_midigpt_assets

        if config is not None and not config.trainer.auto_download_checkpoints:
            return []
        section = getattr(config, "midigpt", None)
        root = checkpoints_dir / model_variant
        provision_root = getattr(section, "source_dir", None)
        return missing_midigpt_assets(
            root, variant=model_variant,
            source_dir=Path(provision_root) / "source" if provision_root is not None else None,
            checkpoint_path=getattr(section, "checkpoint_path", None),
        )
    if backend == "ezaudio":
        from arrietty.configs.ezaudio import ASSET_NAMES
        from arrietty.assets.ezaudio import asset_root, missing_ezaudio_assets, verify_ezaudio_assets

        if model_variant not in ASSET_NAMES:
            return [f"unsupported variant: {model_variant}"]
        model, model_config, text_encoder = ASSET_NAMES[model_variant]
        if config is not None:
            section = config.ezaudio
            trainer = getattr(config, "trainer", None)
            if bool(getattr(trainer, "auto_download_checkpoints", False)):
                missing = missing_ezaudio_assets(checkpoints_dir, model_variant)
                if not missing:
                    paths = verify_ezaudio_assets(asset_root(checkpoints_dir, model_variant), model_variant)
                    for key, value in paths.items():
                        if hasattr(section, key):
                            setattr(section, key, value)
                return missing
            required_files = (
                ("model_checkpoint", section.model_checkpoint),
                ("model_config", section.model_config),
                ("vae_checkpoint", section.vae_checkpoint),
                ("vae_config", section.vae_config),
            )
            missing = [name for name, path in required_files if path is None or not Path(path).is_file()]
            if section.text_encoder_snapshot is None or not Path(section.text_encoder_snapshot).is_dir():
                missing.append("text_encoder_snapshot")
            return missing
        return missing_ezaudio_assets(checkpoints_dir, model_variant)
    if backend == "phraseldm":
        from arrietty.configs.phraseldm import VARIANTS

        if model_variant not in VARIANTS:
            return [f"unsupported variant: {model_variant}"]
        if config is not None:
            section = config.phraseldm
            directories = [("model_dir", section.model_dir)]
            if config.run_mode != "train":
                directories.extend((("vae_dir", section.vae_dir), ("tokenizer_dir", section.tokenizer_dir)))
            return [name for name, path in directories if path is None or not Path(path).is_dir()]
        root = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        required = (
            "phrase-ldm-uncond/config.json",
            "phrase-ldm-uncond/model.safetensors",
        )
        return [relative for relative in required if not (root / relative).is_file()]
    if backend == "rule_guided_music":
        if model_variant != "dit-rotary-xl-8":
            return [f"unsupported variant: {model_variant}"]
        if config is not None:
            section = config.rule_guided_music
            required = (
                ("vae_checkpoint", section.vae_checkpoint),
                ("diffusion_checkpoint", section.diffusion_checkpoint),
            )
            return [name for name, path in required if path is None or not Path(path).is_file()]
        root = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        required = ("epoch_14.ckpt", "ema_0.9999_1200000.pt")
        return [relative for relative in required if not (root / relative).is_file()]
    if backend == "mupt":
        return missing_mupt_checkpoints(checkpoints_dir, model_variant)
    if backend == "musemorphose":
        return missing_musemorphose_checkpoints(checkpoints_dir, model_variant)
    if backend == "riffusion":
        return missing_riffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "pop2piano":
        return missing_pop2piano_checkpoints(checkpoints_dir, model_variant)
    if backend == "anticipatory":
        return missing_anticipatory_checkpoints(checkpoints_dir, model_variant)
    if backend == "dance_diffusion":
        return missing_dance_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "spectrogram_diffusion":
        return missing_spectrogram_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "vampnet":
        return missing_vampnet_checkpoints(checkpoints_dir, model_variant)
    if backend == "coconet":
        return missing_coconet_checkpoints(checkpoints_dir, model_variant)
    if backend == "seedvc":
        return missing_seedvc_checkpoints(checkpoints_dir, model_variant)
    if backend == "textune":
        return missing_textune_checkpoints(checkpoints_dir, model_variant)
    if backend == "tunesformer":
        return missing_tunesformer_checkpoints(checkpoints_dir, model_variant)
    if backend == "themetransformer":
        return missing_themetransformer_checkpoints(checkpoints_dir, model_variant)
    if backend == "melodyt5":
        return missing_melodyt5_checkpoints(checkpoints_dir, model_variant)
    if backend == "text2score":
        return missing_text2score_checkpoints(checkpoints_dir, model_variant)
    if backend == "sonicmaster":
        return missing_sonicmaster_checkpoints(checkpoints_dir, model_variant)
    if backend == "orpheus":
        return missing_orpheus_checkpoints(checkpoints_dir, model_variant)
    if backend == "giantmusic":
        return missing_giantmusic_checkpoints(checkpoints_dir, model_variant)
    if backend == "chatmusician":
        return missing_chatmusician_checkpoints(checkpoints_dir, model_variant)
    if backend == "llambada":
        return missing_llambada_checkpoints(checkpoints_dir, model_variant)
    if backend == "songcomposer":
        return missing_songcomposer_checkpoints(checkpoints_dir, model_variant)
    if backend == "songecho":
        return missing_songecho_checkpoints(checkpoints_dir, model_variant)
    if backend == "tangoflux":
        return missing_tangoflux_checkpoints(checkpoints_dir, model_variant)
    if backend == "lumina_t2music":
        return missing_lumina_t2music_checkpoints(checkpoints_dir, model_variant)
    if backend == "musegran":
        from arrietty.assets.musegran import verify_musegran_converted
        from arrietty.musegran_components import verify_musegran_components

        variant = {"Qo": "musegran-qo", "Co": "musegran-co"}.get(model_variant, model_variant)
        missing: list[str] = []
        try:
            verify_musegran_converted(checkpoints_dir / "converted" / variant, variant)
        except (OSError, RuntimeError, ValueError) as exc:
            missing.append(f"MuseGran converted {variant} assets: {exc}")
        try:
            verify_musegran_components(checkpoints_dir / "components", variant)
        except (OSError, RuntimeError, ValueError) as exc:
            missing.append(f"MuseGran pinned {variant} components: {exc}")
        return missing
    if backend == "audiox":
        if model_variant != "audiox-base":
            raise ValueError("AudioX supports only audiox-base")
        from arrietty.assets.audiox import verify_audiox_runtime_assets
        try:
            verify_audiox_runtime_assets(checkpoints_dir)
        except (OSError, RuntimeError, ValueError) as exc:
            return [f"AudioX converted pinned Base assets: {exc}"]
        return []
    if backend == "mlp_singer":
        return missing_mlp_singer_checkpoints(checkpoints_dir, model_variant)
    if backend == "ddsp_svc":
        return missing_ddsp_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "composers_assistant":
        return missing_composers_assistant_checkpoints(checkpoints_dir, model_variant)
    if backend == "stylesinger":
        return missing_stylesinger_checkpoints(checkpoints_dir, model_variant)
    if backend == "anyaccomp":
        return missing_anyaccomp_checkpoints(checkpoints_dir, model_variant)
    if backend == "lada_band":
        return missing_lada_band_checkpoints(checkpoints_dir, model_variant)
    if backend == "musicon_gen":
        return missing_musicon_gen_checkpoints(checkpoints_dir)
    if backend == "yingmusic_singer":
        if config is not None and config.yingmusic_singer.engine == "cpu":
            return []
        return missing_yingmusic_singer_checkpoints(checkpoints_dir, model_variant)
    if backend == "yingmusic_singer_v1":
        return missing_yingmusic_singer_v1_checkpoints(checkpoints_dir, model_variant)
    if backend == "ddsp_timbre":
        return missing_ddsp_timbre_checkpoints(checkpoints_dir, model_variant)
    if backend == "midi_ddsp":
        return missing_midi_ddsp_checkpoints(checkpoints_dir, model_variant)
    if backend == "ddsp_piano":
        return missing_ddsp_piano_checkpoints(checkpoints_dir, model_variant)
    if backend == "prompt_singer":
        return missing_prompt_singer_checkpoints(checkpoints_dir, model_variant)
    if backend == "musecoco":
        return missing_musecoco_checkpoints(checkpoints_dir, model_variant)
    if backend == "m2ugen":
        return missing_m2ugen_checkpoints(checkpoints_dir, model_variant)
    if backend == "rave":
        return missing_rave_checkpoints(checkpoints_dir, model_variant)
    if backend == "rift_svc":
        return missing_rift_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "hq_svc":
        return missing_hq_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "samoye_svc":
        return missing_samoye_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "freesvc":
        return missing_freesvc_checkpoints(checkpoints_dir, model_variant)
    if backend == "fish_diffusion":
        return missing_fish_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "rvc":
        return missing_rvc_checkpoints(checkpoints_dir, model_variant)
    if backend == "nnsvs":
        return missing_nnsvs_checkpoints(checkpoints_dir, model_variant)
    if backend == "magenta_rnn":
        return missing_magenta_rnn_checkpoints(checkpoints_dir, model_variant)
    if backend == "notochord":
        return missing_notochord_checkpoints(checkpoints_dir, model_variant)
    if backend == "aria":
        return missing_aria_checkpoints(checkpoints_dir, model_variant)
    if backend == "moonbeam":
        return missing_moonbeam_checkpoints(checkpoints_dir, model_variant)
    if backend == "music_transformer":
        return missing_music_transformer_checkpoints(checkpoints_dir, model_variant)
    if backend == "gansynth":
        return missing_gansynth_checkpoints(checkpoints_dir, model_variant)
    if backend == "nsynth":
        return missing_nsynth_checkpoints(checkpoints_dir, model_variant)
    if backend == "jukebox":
        return missing_jukebox_checkpoints(checkpoints_dir, model_variant)
    if backend == "musika":
        return missing_musika_checkpoints(checkpoints_dir, model_variant)
    if backend == "arranger":
        return missing_arranger_checkpoints(checkpoints_dir, model_variant)
    if backend == "musicvae":
        return missing_musicvae_checkpoints(checkpoints_dir, model_variant)
    if backend == "ming_omni_tts":
        return missing_ming_omni_tts_checkpoints(checkpoints_dir, model_variant)
    if backend == "tcsinger":
        return missing_tcsinger_checkpoints(checkpoints_dir, model_variant)
    if backend == "espnet_svs":
        return missing_espnet_svs_checkpoints(checkpoints_dir, model_variant)
    if backend == "musicldm":
        return missing_musicldm_checkpoints(checkpoints_dir)
    if backend == "versband":
        return missing_versband_checkpoints(checkpoints_dir)
    if backend == "vidmuse":
        return missing_vidmuse_checkpoints(checkpoints_dir, model_variant)
    if backend == "muse":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing: list[str] = []
        if not (variant_dir / "config.json").is_file():
            missing.append(f"{model_variant}/config.json")
        if not any(variant_dir.glob("*.safetensors")):
            missing.append(f"{model_variant}/*.safetensors")
        return missing
    if backend == "musicgen":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        return [f"{model_variant}/{name}" for name in missing_musicgen_snapshot(variant_dir, model_variant)]
    if backend == "songgen":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing = missing_songgen_snapshot(variant_dir, model_variant, require_generation_assets=True)
        if not (checkpoints_dir / "xcodec" / SONGGEN_XCODEC_FILE).is_file():
            missing.append(f"xcodec/{SONGGEN_XCODEC_FILE}")
        for directory in ("hubert_base_general_audio", "MERT-v1-330M"):
            missing.extend(missing_songgen_snapshot(checkpoints_dir / directory, directory))
        return missing
    if backend == "minimax_music3":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing = [name for name in MINIMAX_MUSIC3_FILES if not (variant_dir / name).is_file()]
        if not (variant_dir / "official" / "dav.pth").is_file():
            missing.append("official/dav.pth")
        return missing
    if backend == "acemusic_flash":
        if model_variant not in ACEMUSIC_FLASH_VARIANTS:
            return [f"unsupported variant: {model_variant}"]
        if config is not None:
            from arrietty.assets.acemusic_flash import missing_acemusic_flash_assets

            return missing_acemusic_flash_assets(config)
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        lm_subdir = {"acemusic_flash_bf16": "lm", "acemusic_flash_fp8": "lm-fp8", "acemusic_flash_int8": "lm-int8", "acemusic_flash_int4": "lm-int4"}[model_variant]
        required = (
            "config.json", f"{lm_subdir}/config.json", f"{lm_subdir}/model.safetensors",
            "dit/config.json", "dit/weights.safetensors", "decoder/config.json", "decoder/weights.safetensors",
        )
        return [name for name in required if not (variant_dir / name).is_file() or not (variant_dir / name).stat().st_size]
    if backend == "yue":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing: list[str] = []
        if not variant_dir.is_dir() or not (variant_dir / "config.json").is_file():
            missing.append(model_variant)
        missing.extend(
            missing_songgeneration_inventory(
                checkpoints_dir / SONGGENERATION_RUNTIME_DIR,
                SONGGENERATION_RUNTIME_DIR,
            )
        )
        return missing
    if backend == "yue2":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        return [
            *missing_yue2_snapshot(variant_dir, model_variant, tokenizer=True),
            *missing_yue2_snapshot(checkpoints_dir / "YuE2-Vae", "YuE2-Vae"),
        ]
    if backend == "funmusic":
        from arrietty.assets.funmusic import missing_funmusic_assets

        configured_checkpoint = getattr(getattr(config, "funmusic", None), "checkpoint_path", None)
        variant_dir = Path(configured_checkpoint).parent if configured_checkpoint else checkpoints_dir / model_variant
        return [f"{model_variant}/{name}" for name in missing_funmusic_assets(variant_dir, model_variant)]
    if backend == "songgeneration":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        return [
            *missing_songgeneration_inventory(variant_dir, model_variant),
            *missing_songgeneration_inventory(
                checkpoints_dir / SONGGENERATION_RUNTIME_DIR,
                SONGGENERATION_RUNTIME_DIR,
            ),
        ]
    if backend == "diffrhythm2":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing: list[str] = []
        for filename in DIFFRHYTHM2_FILES:
            if not _valid_diffrhythm2_file(variant_dir / filename, filename):
                missing.append(filename)
        missing.extend(missing_diffrhythm_g2p(checkpoints_dir))
        missing.extend(missing_diffrhythm_muq(checkpoints_dir))
        return missing
    if backend == "heartlib":
        return missing_heartlib_assets(checkpoints_dir, model_variant)
    if backend == "shao":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        missing: list[str] = []
        if not (variant_dir / "dac_rvq_2490000.ckpt").is_file():
            missing.append("dac_rvq_2490000.ckpt")
        # Backbone: either the converted HF dir OR the raw Megatron distcp (auto-converted on
        # first train). Missing only if neither is present.
        has_hf = (variant_dir / "backbone_hf" / "config.json").is_file()
        has_distcp = (variant_dir / "backbone" / "iter_0036000").is_dir()
        if not has_hf and not has_distcp:
            missing.append("backbone_hf/ or backbone/iter_0036000/")
        return missing
    from arrietty.configs.audio_midi import FOLEY_SVC_VARIANTS, OPEN_GENERATION_VARIANTS, VOCAL_VARIANTS
    from arrietty.configs.audio_midi import VARIANTS as AUDIO_MIDI_VARIANTS
    from arrietty.configs.music_captioning import CLASSIC_CAPTIONERS, SPECIALIZED_CAPTIONERS
    from arrietty.configs.music_captioning import MODELS as CAPTION_MODELS

    if backend in CAPTION_MODELS:
        if model_variant not in CAPTION_MODELS[backend]:
            return [f"unsupported variant: {model_variant}"]
        settings = getattr(config, "music_captioning", None) if config is not None else None
        if getattr(settings, "engine", "cpu") == "native":
            if backend in CLASSIC_CAPTIONERS | SPECIALIZED_CAPTIONERS | {"music_flamingo", "tempo_rl_music"}:
                from arrietty.training.music_captioning_native import native_checkpoint

                try:
                    native_checkpoint(config)
                except ConfigError as exc:
                    return [str(exc)]
                return []
            checkpoint = settings.native_checkpoint or config.trainer.checkpoints_dir / config.trainer.model_variant
            return [] if (checkpoint / "config.json").is_file() else ["native_checkpoint"]
        return []

    if backend in AUDIO_MIDI_VARIANTS:
        if backend in VOCAL_VARIANTS and config is not None and config.audio_midi.engine == "native":
            from arrietty.training.vocal_native import native_preflight

            native_preflight(config)
        if backend == "sam_audio" and config is not None and config.audio_midi.engine == "native":
            from arrietty.training.audio_midi import sam_preflight

            sam_preflight(config)
        if backend == "deformer" and config is not None and config.audio_midi.engine == "native":
            from arrietty.training.audio_midi import deformer_preflight

            deformer_preflight(config)
        if backend in FOLEY_SVC_VARIANTS.keys() | OPEN_GENERATION_VARIANTS.keys() and config is not None and config.audio_midi.engine == "native":
            from arrietty.training.foley_svc import native_preflight

            native_preflight(config)
        return []
    if backend == "magenta_rt":
        from arrietty.assets.magenta_rt import model_file, resolve_engine

        if config is not None and (config.run_mode == "train" or config.magenta_rt.engine == "mock"):
            return []
        engine = resolve_engine(config.magenta_rt.engine if config is not None else "auto")
        model = model_file(checkpoints_dir, model_variant, engine)
        return [] if model.is_file() else [str(model.relative_to(checkpoints_dir))]
    if backend == "stable_audio3":
        if model_variant not in STABLE_AUDIO3_VARIANTS:
            return [model_variant]
        return []
    missing: list[str] = []
    if not (checkpoints_dir / "vae").is_dir():
        missing.append("vae")
    if not (checkpoints_dir / "Qwen3-Embedding-0.6B").is_dir():
        missing.append("Qwen3-Embedding-0.6B")
    if not (checkpoints_dir / "acestep-5Hz-lm-1.7B").is_dir():
        missing.append("acestep-5Hz-lm-1.7B")
    if not (checkpoints_dir / "acestep-v15-turbo").is_dir():
        missing.append("acestep-v15-turbo")
    if not expected_variant_dir(checkpoints_dir, model_variant).is_dir():
        missing.append(model_variant)
    return missing
def download_required_checkpoints(
    checkpoints_dir: Path, model_variant: str, *, backend: str = "acestep",
    config: Any | None = None, cancel_requested: Callable[[], bool] | None = None,
) -> dict[str, str]:
    if backend == "magenta_rt":
        raise RuntimeError("Provision Magenta RealTime assets with upstream mrt in the configured asset directory.")
    if backend == "ezaudio":
        from arrietty.assets.ezaudio import bundled_source_dir, download_ezaudio_assets

        paths = download_ezaudio_assets(checkpoints_dir, model_variant, cancel_requested=cancel_requested)
        if config is not None:
            for key, value in paths.items():
                if hasattr(config.ezaudio, key):
                    setattr(config.ezaudio, key, Path(value))
            config.ezaudio.source_dir = bundled_source_dir()
        return paths
    if backend == "midigpt":
        from arrietty.assets.midigpt import provision_midigpt_assets

        if config is None:
            raise RuntimeError("MIDI-GPT automatic provisioning requires the loaded config")
        section = config.midigpt
        return provision_midigpt_assets(
            checkpoints_dir / model_variant, variant=model_variant,
            source_dir=Path(section.source_dir) / "source",
            checkpoint_path=section.checkpoint_path,
        )
    if backend == "tria":
        from arrietty.assets.tria import provision_tria_assets

        if config is None:
            raise RuntimeError("TRIA automatic provisioning requires the loaded config")
        section = config.tria
        return provision_tria_assets(
            checkpoints_dir / model_variant,
            model_variant=model_variant,
            source_dir=section.source_dir,
            checkpoint_path=section.checkpoint_path,
            dac_path=section.dac_path,
        )
    if backend == "deepafx_st":
        from arrietty.assets.deepafx import provision_deepafx_assets
        from arrietty.configs.deepafx_st import VARIANT

        if model_variant != VARIANT:
            raise RuntimeError(f"Unsupported DeepAFx-ST variant: {model_variant}")
        if config is None:
            raise RuntimeError("DeepAFx-ST automatic provisioning requires the loaded config")
        section = config.deepafx_st
        return provision_deepafx_assets(
            checkpoints_dir,
            source_path=section.source_path,
            checkpoint_path=section.checkpoint_path,
            asset_manifest=section.asset_manifest,
        )
    if backend == "ultimate_drums":
        from arrietty.assets.ultimate_drums import provision_ultimate_drums_assets

        if config is None:
            raise RuntimeError("Ultimate Drums automatic provisioning requires the loaded config")
        return provision_ultimate_drums_assets(
            checkpoints_dir,
            source_dir=config.ultimate_drums.source_dir,
            checkpoint_path=config.ultimate_drums.checkpoint_path,
        )
    if backend == "diffsinger":
        managed = managed_diffsinger_assets(checkpoints_dir)
        managed_root = next(iter(managed.values())).parent
        source_path = managed_source_dir(checkpoints_dir)
        source_is_managed = True
        if config is not None:
            configured = {key: Path(getattr(config.diffsinger, key)) for key in managed}
            source_path = Path(config.diffsinger.source_dir)
            source_is_managed = source_path == managed_source_dir(checkpoints_dir)
            missing_explicit = [key for key, path in configured.items() if path != managed[key] and not path.is_file()]
            if missing_explicit:
                raise RuntimeError(
                    "DiffSinger explicit asset paths are missing: " + ", ".join(missing_explicit)
                )
            if not source_is_managed and not source_path.is_dir():
                raise RuntimeError("DiffSinger explicit asset paths are missing: source_dir")
            if all(configured[key] != managed[key] for key in managed) and not source_is_managed:
                return {}
        publication_parent = managed_root.parent
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(publication_parent, 0o700)
        except FileExistsError:
            pass
        metadata = os.stat(publication_parent, follow_symlinks=False)
        if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o700:
            raise RuntimeError(
                "DiffSinger managed publication container must be an owned mode-0700 directory: "
                f"{publication_parent}"
            )
        if hasattr(os, "geteuid") and metadata.st_uid != os.geteuid():
            raise RuntimeError(f"DiffSinger managed publication container has a foreign owner: {publication_parent}")
        result = publish_diffsinger_source(source_path) if source_is_managed else {}
        if config is None or any(configured[key] == managed[key] for key in managed):
            result.update(publish_diffsinger_assets(managed_root))
        return result
    if backend == "songbloom":
        if config is not None and (
            not config.trainer.auto_download_checkpoints or config.trainer.asset_offline_mode
        ):
            raise ConfigError("SongBloom checkpoint downloads are disabled")
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend="songbloom")
        section = getattr(config, "songbloom", None)
        return download_songbloom_checkpoints(
            checkpoints_dir, model_variant, variant_dir,
            pos_model_path=getattr(section, "pos_model_path", None), cancel_requested=cancel_requested,
        )
    if backend == "phraseldm":
        return download_phraseldm_checkpoints(checkpoints_dir, model_variant)
    if backend == "rule_guided_music":
        return download_rule_guided_music_checkpoints(
            checkpoints_dir, model_variant, config=config,
        )
    if backend == "muse":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        if not missing_checkpoints(checkpoints_dir, model_variant, backend=backend):
            return {}
        variant_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=MUSE_BASE_REPOS[model_variant], repo_type="model", local_dir=str(variant_dir))
        return {"variant": str(variant_dir)}
    if backend == "musicgen":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        return download_musicgen_snapshot(variant_dir, model_variant, MUSICGEN_REPOS[model_variant])
    if backend == "songgen":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        results: dict[str, str] = {}
        if missing_songgen_snapshot(variant_dir, model_variant, require_generation_assets=True):
            variant_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=SONGGEN_REPOS[model_variant], repo_type="model", local_dir=str(variant_dir))
            results["variant"] = str(variant_dir)
        xcodec_dir = checkpoints_dir / "xcodec"
        if not (xcodec_dir / SONGGEN_XCODEC_FILE).is_file():
            xcodec_dir.mkdir(parents=True, exist_ok=True)
            hf_hub_download(repo_id=SONGGEN_XCODEC_REPO, filename=SONGGEN_XCODEC_FILE, local_dir=str(xcodec_dir))
            results["xcodec"] = str(xcodec_dir / SONGGEN_XCODEC_FILE)
        for name, repo in (("hubert_base_general_audio", SONGGEN_HUBERT_REPO), ("MERT-v1-330M", SONGGEN_MERT_REPO)):
            directory = checkpoints_dir / name
            if missing_songgen_snapshot(directory, name):
                revision = SONGGEN_MERT_REVISION if name == "MERT-v1-330M" else None
                snapshot_download(repo_id=repo, repo_type="model", revision=revision, local_dir=str(directory))
                results[name] = str(directory)
        return results
    if backend == "openmusic":
        return download_openmusic_checkpoints(checkpoints_dir)
    if backend == "mustango":
        return download_mustango_checkpoints(checkpoints_dir, model_variant)
    if backend == "fluxmusic":
        return download_fluxmusic_checkpoints(checkpoints_dir, model_variant)
    if backend == "audioldm2":
        return download_audioldm2_assets(checkpoints_dir, model_variant)
    if backend in {"audioldm", "tango", "tango2"}:
        return download_audio_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "audiogen":
        return download_audiogen_assets(checkpoints_dir / model_variant)
    if backend == "musicgen_style":
        return download_musicgen_style_assets(checkpoints_dir / model_variant)
    if backend == "magnet":
        from arrietty.assets.magnet import download_magnet_assets
        return download_magnet_assets(checkpoints_dir / model_variant, model_variant)
    if backend == "jasco":
        return download_audiocraft_checkpoints(checkpoints_dir, model_variant)
    if backend == "diffrhythm":
        return download_diffrhythm_checkpoints(checkpoints_dir, model_variant)
    if backend == "stable_audio_open":
        return download_stable_audio_open_checkpoints(checkpoints_dir)
    if backend == "musecontrollite":
        return {}
    if backend == "versband":
        return download_versband_checkpoints(checkpoints_dir)
    if backend == "vidmuse":
        return download_vidmuse_checkpoints(checkpoints_dir, model_variant)
    if backend == "notagen":
        return download_notagen_checkpoints(checkpoints_dir, model_variant)
    if backend == "midi_llm":
        return download_midi_llm_checkpoints(checkpoints_dir, model_variant)
    if backend == "mupt":
        return download_mupt_checkpoints(checkpoints_dir, model_variant)
    if backend == "musemorphose":
        return download_musemorphose_checkpoints(checkpoints_dir, model_variant)
    if backend == "riffusion":
        return download_riffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "pop2piano":
        return download_pop2piano_checkpoints(checkpoints_dir, model_variant)
    if backend == "anticipatory":
        return download_anticipatory_checkpoints(checkpoints_dir, model_variant)
    if backend == "dance_diffusion":
        return download_dance_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "spectrogram_diffusion":
        return download_spectrogram_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "vampnet":
        return download_vampnet_checkpoints(
            checkpoints_dir, model_variant, cancel_requested=cancel_requested,
        )
    if backend == "coconet":
        return download_coconet_checkpoints(
            checkpoints_dir, model_variant, cancel_requested=cancel_requested,
        )
    if backend == "seedvc":
        return download_seedvc_checkpoints(checkpoints_dir, model_variant)
    if backend == "textune":
        return download_textune_checkpoints(checkpoints_dir, model_variant)
    if backend == "tunesformer":
        return download_tunesformer_checkpoints(checkpoints_dir, model_variant)
    if backend == "themetransformer":
        return download_themetransformer_checkpoints(checkpoints_dir, model_variant)
    if backend == "melodyt5":
        return download_melodyt5_checkpoints(checkpoints_dir, model_variant)
    if backend == "text2score":
        return download_text2score_checkpoints(checkpoints_dir, model_variant)
    if backend == "sonicmaster":
        return download_sonicmaster_checkpoints(checkpoints_dir, model_variant)
    if backend == "orpheus":
        return download_orpheus_checkpoints(checkpoints_dir, model_variant)
    if backend == "giantmusic":
        return download_giantmusic_checkpoints(checkpoints_dir, model_variant)
    if backend == "chatmusician":
        return download_chatmusician_checkpoints(checkpoints_dir, model_variant)
    if backend == "llambada":
        return download_llambada_checkpoints(checkpoints_dir, model_variant)
    if backend == "songcomposer":
        return download_songcomposer_checkpoints(checkpoints_dir, model_variant)
    if backend == "songecho":
        return download_songecho_checkpoints(checkpoints_dir, model_variant)
    if backend == "tangoflux":
        return download_tangoflux_checkpoints(checkpoints_dir, model_variant)
    if backend == "lumina_t2music":
        return download_lumina_t2music_checkpoints(checkpoints_dir, model_variant)
    if backend == "musegran":
        raise RuntimeError(
            "MuseGran automatic checkpoint setup is disabled: download the pinned Zenodo files "
            "and encoder snapshots, then convert the verified pickle checkpoints in an isolated "
            "no-network/no-secrets environment before selecting the converted assets"
        )
    if backend == "audiox":
        if model_variant != "audiox-base":
            raise ValueError("AudioX supports only audiox-base")
        from arrietty.assets.audiox import download_audiox_base_assets
        assets = download_audiox_base_assets(
            checkpoints_dir,
            cancel_requested=cancel_requested,
        )
        return {name: str(path) for name, path in assets.items()}
    if backend == "mlp_singer":
        return download_mlp_singer_checkpoints(checkpoints_dir, model_variant)
    if backend == "ddsp_svc":
        return download_ddsp_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "composers_assistant":
        return download_composers_assistant_checkpoints(checkpoints_dir, model_variant)
    if backend == "stylesinger":
        return download_stylesinger_checkpoints(checkpoints_dir, model_variant)
    if backend == "anyaccomp":
        return download_anyaccomp_checkpoints(checkpoints_dir, model_variant)
    if backend == "lada_band":
        return download_lada_band_checkpoints(checkpoints_dir, model_variant)
    if backend == "musicon_gen":
        return download_musicon_gen_checkpoints(checkpoints_dir)
    if backend == "yingmusic_singer":
        return download_yingmusic_singer_checkpoints(checkpoints_dir, model_variant)
    if backend == "yingmusic_singer_v1":
        return download_yingmusic_singer_v1_checkpoints(checkpoints_dir, model_variant)
    if backend == "ddsp_timbre":
        return download_ddsp_timbre_checkpoints(checkpoints_dir, model_variant)
    if backend == "midi_ddsp":
        return download_midi_ddsp_checkpoints(checkpoints_dir, model_variant)
    if backend == "ddsp_piano":
        return download_ddsp_piano_checkpoints(checkpoints_dir, model_variant)
    if backend == "prompt_singer":
        return download_prompt_singer_checkpoints(checkpoints_dir, model_variant)
    if backend == "musecoco":
        return download_musecoco_checkpoints(checkpoints_dir, model_variant)
    if backend == "m2ugen":
        return download_m2ugen_checkpoints(checkpoints_dir, model_variant)
    if backend == "rave":
        return download_rave_checkpoints(checkpoints_dir, model_variant)
    if backend == "rift_svc":
        return download_rift_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "hq_svc":
        return download_hq_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "samoye_svc":
        return download_samoye_svc_checkpoints(checkpoints_dir, model_variant)
    if backend == "freesvc":
        return download_freesvc_checkpoints(checkpoints_dir, model_variant)
    if backend == "fish_diffusion":
        return download_fish_diffusion_checkpoints(checkpoints_dir, model_variant)
    if backend == "rvc":
        return download_rvc_checkpoints(checkpoints_dir, model_variant)
    if backend == "nnsvs":
        return download_nnsvs_checkpoints(checkpoints_dir, model_variant)
    if backend == "magenta_rnn":
        return download_magenta_rnn_checkpoints(checkpoints_dir, model_variant)
    if backend == "notochord":
        return download_notochord_checkpoints(checkpoints_dir, model_variant)
    if backend == "aria":
        return download_aria_checkpoints(checkpoints_dir, model_variant)
    if backend == "moonbeam":
        return download_moonbeam_checkpoints(checkpoints_dir, model_variant)
    if backend == "music_transformer":
        return download_music_transformer_checkpoints(checkpoints_dir, model_variant)
    if backend == "gansynth":
        return download_gansynth_checkpoints(checkpoints_dir, model_variant)
    if backend == "nsynth":
        return download_nsynth_checkpoints(checkpoints_dir, model_variant)
    if backend == "jukebox":
        return download_jukebox_checkpoints(checkpoints_dir, model_variant)
    if backend == "musika":
        return download_musika_checkpoints(checkpoints_dir, model_variant)
    if backend == "arranger":
        return download_arranger_checkpoints(checkpoints_dir, model_variant)
    if backend == "musicvae":
        return download_musicvae_checkpoints(checkpoints_dir, model_variant)
    if backend == "ming_omni_tts":
        return download_ming_omni_tts_checkpoints(checkpoints_dir, model_variant)
    if backend == "tcsinger":
        return download_tcsinger_checkpoints(checkpoints_dir, model_variant)
    if backend == "espnet_svs":
        return download_espnet_svs_checkpoints(checkpoints_dir, model_variant)
    if backend == "musicldm":
        return download_musicldm_checkpoints(checkpoints_dir)
    if backend == "minimax_music3":
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        variant_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, str] = {}
        for filename in MINIMAX_MUSIC3_FILES:
            if not (variant_dir / filename).is_file():
                hf_hub_download(repo_id=MINIMAX_MUSIC3_COMFY_REPO, filename=filename, local_dir=str(variant_dir))
                results[filename] = str(variant_dir / filename)
        official_dir = variant_dir / "official"
        if not (official_dir / "dav.pth").is_file():
            official_dir.mkdir(parents=True, exist_ok=True)
            hf_hub_download(repo_id=MINIMAX_MUSIC3_OFFICIAL_REPO, filename="dav.pth", local_dir=str(official_dir))
            results["dav.pth"] = str(official_dir / "dav.pth")
        return results
    if backend == "acemusic_flash":
        if model_variant not in ACEMUSIC_FLASH_VARIANTS:
            raise ConfigError(f"Unsupported ACE Music Flash variant: {model_variant}")
        from arrietty.assets.acemusic_flash import download_acemusic_flash_assets

        return download_acemusic_flash_assets(checkpoints_dir, model_variant)
    if backend == "funmusic":
        if not missing_checkpoints(checkpoints_dir, model_variant, backend=backend):
            return {}
        return download_funmusic_checkpoints(checkpoints_dir, model_variant)
    if backend == "yue":
        from arrietty.assets.songgeneration import publish_songgeneration_inventory

        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, str] = {}
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend="yue")
        if not variant_dir.is_dir() or not (variant_dir / "config.json").is_file():
            repo_id = yue_model_repo(model_variant)
            snapshot_download(
                repo_id=repo_id,
                revision=YUE_STAGE1_REVISIONS.get(repo_id),
                repo_type="model",
                local_dir=str(variant_dir),
            )
            results["variant"] = str(variant_dir)
        runtime_dir = checkpoints_dir / SONGGENERATION_RUNTIME_DIR
        if missing_songgeneration_inventory(runtime_dir, SONGGENERATION_RUNTIME_DIR):
            publish_songgeneration_inventory(runtime_dir, SONGGENERATION_RUNTIME_DIR)
            results[SONGGENERATION_RUNTIME_DIR] = str(runtime_dir)
        return results
    if backend == "yue2":
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, str] = {}
        variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend=backend)
        if missing_yue2_snapshot(variant_dir, model_variant, tokenizer=True):
            snapshot_download(repo_id="m-a-p/YuE2-3B", revision=YUE2_MODEL_REVISION,
                              repo_type="model", local_dir=str(variant_dir))
            results["variant"] = str(variant_dir)
        vae_dir = checkpoints_dir / "YuE2-Vae"
        if missing_yue2_snapshot(vae_dir, "YuE2-Vae"):
            snapshot_download(repo_id="m-a-p/YuE2-Vae", revision=YUE2_VAE_REVISION,
                              repo_type="model", local_dir=str(vae_dir))
            results["vae"] = str(vae_dir)
        return results
    if backend == "stable_audio3":
        # Stable Audio 3 weights are resolved at runtime by the upstream vendor
        # code via model_cfg.resolve(), keyed on the variant string.  The
        # checkpoints_dir / auto_download path in arrietty does not apply here.
        _log.info(
            "stable_audio3: checkpoints_dir/auto_download not used for this backend; "
            "weights are resolved by the upstream vendor repo at training time."
        )
        return {}
    if backend == "diffrhythm2":
        return _download_diffrhythm2_checkpoints(checkpoints_dir, model_variant)
    if backend == "songgeneration":
        return _download_songgeneration_checkpoints(checkpoints_dir, model_variant)
    if backend == "heartlib":
        return _download_heartlib_checkpoints(checkpoints_dir, model_variant)
    if backend == "shao":
        return _download_shao_checkpoints(checkpoints_dir, model_variant)
    if backend != "acestep":
        raise ValueError(
            f"Automatic checkpoint download is not supported for backend {backend!r}."
        )
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    if any(
        not (checkpoints_dir / name).is_dir()
        for name in ("vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B", "acestep-v15-turbo")
    ):
        snapshot_download(
            repo_id=CORE_REPO,
            revision=CORE_REVISION,
            repo_type="model",
            local_dir=str(checkpoints_dir),
            allow_patterns=CORE_PATTERNS,
        )
        results["core"] = str(checkpoints_dir)
    variant_dir = expected_variant_dir(checkpoints_dir, model_variant)
    if not variant_dir.is_dir():
        snapshot_download(
            repo_id=VARIANT_REPOS[model_variant],
            revision=VARIANT_REVISIONS[model_variant],
            repo_type="model",
            local_dir=str(variant_dir),
        )
        results["variant"] = str(variant_dir)
    return results
def _download_diffrhythm2_checkpoints(checkpoints_dir: Path, model_variant: str) -> dict[str, str]:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend="diffrhythm2")
    variant_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for filename in DIFFRHYTHM2_FILES:
        target = variant_dir / filename
        if not _valid_diffrhythm2_file(target, filename):
            if target.exists():
                raise RuntimeError(f"Refusing to replace invalid DiffRhythm2 asset: {target}")
            hf_hub_download(
                repo_id=DIFFRHYTHM2_REPO,
                revision=DIFFRHYTHM2_REVISION,
                filename=filename,
                local_dir=str(variant_dir),
            )
            if not _valid_diffrhythm2_file(target, filename):
                target.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded DiffRhythm2 asset failed its integrity check: {target}")
            results[filename] = str(target)
    results.update(download_diffrhythm_g2p(checkpoints_dir))
    results.update(download_diffrhythm_muq(checkpoints_dir))
    return results
def _download_heartlib_checkpoints(checkpoints_dir: Path, model_variant: str) -> dict[str, str]:
    return download_heartlib_assets(checkpoints_dir, model_variant)

def _download_songgeneration_checkpoints(checkpoints_dir: Path, model_variant: str) -> dict[str, str]:
    return publish_songgeneration_assets(checkpoints_dir, model_variant)
def _download_shao_checkpoints(checkpoints_dir: Path, model_variant: str, *, include_superres: bool = False) -> dict[str, str]:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    variant_dir = expected_variant_dir(checkpoints_dir, model_variant, backend="shao")
    variant_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    allow = list(SHAO_BACKBONE_PATTERNS)
    if include_superres:
        allow += SHAO_SUPERRES_PATTERNS
    has_backbone = (variant_dir / "backbone" / "iter_0036000").is_dir() or (variant_dir / "backbone_hf" / "config.json").is_file()
    if not has_backbone or not (variant_dir / "dac_rvq_2490000.ckpt").is_file():
        snapshot_download(
            repo_id=SHAO_REPO,
            repo_type="model",
            local_dir=str(variant_dir),
            allow_patterns=allow,
        )
        results["variant"] = str(variant_dir)
    return results
