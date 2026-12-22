from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
import hashlib

from arrietty.config import ConfigError


@dataclass(frozen=True, slots=True)
class VendorSource:
    repository: str
    revision: str | None = None
    recursive: bool = False


SONGECHO_SOURCE_FILES = {
    # These digests bind the upstream source bytes at the pinned revision.
    "MuseControlLite_attn_processor.py": "9731cf552a240abbc924d55138bd8ed2e3962507d8e041df72c693be550236cf",
    "melody_processing.py": "e368079f467a552f5306e14a45bce419e511c39c838e022b8d96f44d9a2a5665",
    "stable_audio_multi_cfg_pipe.py": "6e13d2ca60f477857d9c28912be46ec09845c61fa95af74b774966984cbf153e",
    "pipeline.py": "4d20debfc851be115bbe12022dbdee6eca9e43a59d4fcb2372d89bf3ee260974",
}


# Backend source is separate from model weights. Several backends share one
# upstream tree, most notably the AudioCraft family.
#
# Every entry pins an explicit commit so a checkout is reproducible.
# This table is the single source of truth
# for upstream repositories and revisions - scripts/fetch_vendor_assets.py
# derives its own constants from it instead of repeating them.
VENDOR_SOURCES: dict[str, VendorSource] = {
    "acestep": VendorSource("https://github.com/ACE-Step/ACE-Step-1.5.git", "ca1e85fe9430179831e6bc6be790c332190a3866"),
    "diffrhythm": VendorSource("https://github.com/ASLP-lab/DiffRhythm.git", "28ad63c0f096fe2ee258bcabbcf081d5d9366afd"),
    "diffrhythm2": VendorSource("https://github.com/xiaomi-research/diffrhythm2.git", "13a7b091f45124f611e36ee674973234f38d55b6"),
    "fluxmusic": VendorSource("https://github.com/feizc/FluxMusic.git", "126bdcedf6df5e0816a8291c8dad2ea808d1a311"),
    # Submodules are not pinned separately: git resolves them from the gitlinks
    # recorded in the pinned superproject commit, so the recursive clone is
    # reproducible as long as this revision is.
    "funmusic": VendorSource("https://github.com/FunAudioLLM/FunMusic.git", "0aefb55b58b8df91accdc4aed20c99e44741e0a7", recursive=True),
    "heartlib": VendorSource("https://github.com/HeartMuLa/heartlib.git", "a18c8cb54a55b4c24d48a2842542f81da7dedcd2"),
    "jasco": VendorSource("https://github.com/facebookresearch/audiocraft.git", "896ec7c47f5e5d1e5aa1e4b260c4405328bf009d"),
    "magnet": VendorSource("https://github.com/facebookresearch/audiocraft.git", "896ec7c47f5e5d1e5aa1e4b260c4405328bf009d"),
    "magenta_rnn": VendorSource("https://github.com/magenta/magenta.git", "c15687ebd1c1cc12658cd468c737d3c24c02b918"),
    "notochord": VendorSource("https://github.com/Intelligent-Instruments-Lab/notochord.git", "ffa22b9f1eb48d8086ee4f25a37afd577d3e03de"),
    "aria": VendorSource("https://github.com/EleutherAI/aria.git", "c2f67bc90b49335543c0249fe00fb84a9337faf8"),
    "music_transformer": VendorSource("https://github.com/magenta/magenta.git", "c15687ebd1c1cc12658cd468c737d3c24c02b918"),
    "gansynth": VendorSource("https://github.com/magenta/magenta.git", "c15687ebd1c1cc12658cd468c737d3c24c02b918"),
    "nsynth": VendorSource("https://github.com/magenta/magenta.git", "c15687ebd1c1cc12658cd468c737d3c24c02b918"),
    "jukebox": VendorSource("https://github.com/openai/jukebox.git", "08efbbc1d4ed1a3cef96e08a931944c8b4d63bb3"),
    "muse": VendorSource("https://github.com/yuhui1038/Muse.git", "dbc22f83eac3e3e3a6bd44eba2e1c774588c5ff1"),
    "musecontrollite": VendorSource("https://github.com/fundwotsai2001/MuseControlLite.git", "306f561f790b397824259c73bd41fb2acb23a73a"),
    "musicgen_style": VendorSource("https://github.com/facebookresearch/audiocraft.git", "896ec7c47f5e5d1e5aa1e4b260c4405328bf009d"),
    "musicon_gen": VendorSource("https://github.com/YatingMusic/MusiConGen.git", "dee7536a5eb7f4a60e2d302dfc8c481ad4b5bdf0"),
    "audiogen": VendorSource("https://github.com/facebookresearch/audiocraft.git", "896ec7c47f5e5d1e5aa1e4b260c4405328bf009d"),
    "musicldm": VendorSource("https://github.com/RetroCirce/MusicLDM.git", "c8100b562b94e0928a676f5cb81b087fded11422"),
    "mustango": VendorSource("https://github.com/AMAAI-Lab/mustango.git", "22348841584467cae584b0e7864327b379925e01"),
    "musemorphose": VendorSource("https://github.com/YatingMusic/MuseMorphose.git", "069570279db65ffb3914ca9aacab8061badfacb3"),
    "notagen": VendorSource("https://github.com/ElectricAlexis/NotaGen.git", "4553cd743b6b449732baf2a6cc58885fe853b11d"),
    "openmusic": VendorSource("https://github.com/ivcylc/OpenMusic.git", "ceebbdbee6961be7b6402529e437122c240fdef1"),
    "rule_guided_music": VendorSource(
        "https://github.com/yjhuangcd/rule-guided-music.git",
        "8ab4fa72aad202af16c3ddf676615e52d3d85c63",
    ),
    "shao": VendorSource("https://github.com/Shao-Music-AI/Shao.git", "3f338d58c4de1a7a7ddcd887ac5dba163fe0911f"),
    "hq_svc": VendorSource("https://github.com/ShawnPi233/HQ-SVC.git", "853a18883f6d380d5e9f9b4bf244d602b6d9d320"),
    "songecho": VendorSource("https://huggingface.co/fundwotsai2001/Text-to-Music_control_family", "5b01e10b009dc21a98294b848898426051b5a1a7"),
    "yingmusic_singer_v1": VendorSource("https://github.com/GiantAILab/YingMusic-Singer.git", "6d7c453781cdaf286227ba7a51e79d57b19fad71"),
    "songgen": VendorSource("https://github.com/LiuZH-19/SongGen.git", "94d2d20ca882aa55c8e0abc6154a6ac52840c781"),
    # SongGeneration uses the pinned mirror below.
    # Original upstream: https://github.com/tencent-ailab/SongGeneration
    # Source provenance and modifications: vendor/SongGeneration/UPSTREAM_NOTICE.md.
    "songgeneration": VendorSource(
        "https://github.com/syang1993/SongGeneration.git",
        "b1b03ec93a38ae4a566ad8a22010f51dd49cb803",
    ),
    "stable_audio3": VendorSource("https://github.com/Stability-AI/stable-audio-3.git", "a9afb78a0f0fa77d5539e94d568f64c61372ae55"),
    "stable_audio_open": VendorSource("https://github.com/Stability-AI/stable-audio-tools.git", "3241adba4fc2a85cf5b29d9eb68d42f40a28e820"),
    "tango": VendorSource("https://github.com/declare-lab/tango.git", "34ecd38898508017ca937508a047b42817d2b070"),
    "tango2": VendorSource("https://github.com/declare-lab/tango.git", "34ecd38898508017ca937508a047b42817d2b070"),
    "lumina_t2music": VendorSource("https://github.com/Alpha-VLLM/Lumina-T2X.git", "1c606962f95899da711633ee3a333d21c753e2d9"),
    "audiox": VendorSource("https://github.com/ZeyueT/AudioX.git", "3bdfb7081636b9e62224039e37dadaa264dc781f"),
    "musegran": VendorSource("https://github.com/xiaomi-research/musegran.git", "30004b8562f52c73e0a909133793cc232dbe3e9a"),
    "versband": VendorSource("https://github.com/AaronZ345/VersBand.git", "718b17705ff3269becce231ff64f52a1c964246d"),
    "vidmuse": VendorSource("https://github.com/hkust-audio/VidMuse.git", "1e9296e78a85c4a3f291be37a2d6de42c1d26222"),
    "yue": VendorSource("https://github.com/multimodal-art-projection/YuE.git", "9f1394bae1d8d218fea750c1413c2d9d731c7310"),
    "yue2": VendorSource("https://github.com/multimodal-art-projection/YuE.git", "92a73cc7652fcc1f937855e4b765e0a0edd7ff2e"),
}

BUNDLED_VENDOR_DIRS = {
    "acestep": "ACE-Step-1.5",
    "anyaccomp": "AnyAccomp",
    "arranger": "Arranger",
    "audiogen": "AudioCraft",
    "audiox": "AudioX",
    "composers_assistant": "ComposersAssistant",
    "ddsp_piano": "DDSPPiano",
    "ddsp_svc": "DDSPSVC",
    "ddsp_timbre": "DDSP",
    "diffrhythm": "DiffRhythm",
    "diffrhythm2": "DiffRhythm2",
    "espnet_svs": "ESPnetSVS",
    "fish_diffusion": "FishDiffusion",
    "fluxmusic": "FluxMusic",
    "freesvc": "FreeSVC",
    "funmusic": "FunMusic",
    "gansynth": "GANSynth",
    "giantmusic": "GiantMusicTransformer",
    "heartlib": "heartlib",
    "jasco": "AudioCraft",
    "jukebox": "Jukebox",
    "llambada": "Llambada",
    "lumina_t2music": "LuminaT2X",
    "magenta_rnn": "MagentaRNN",
    "magnet": "AudioCraft",
    "midi_ddsp": "MIDIDDSP",
    "ming_omni_tts": "MingOmniTTS",
    "mlp_singer": "MLPSinger",
    "muse": "Muse",
    "musecoco": "MuseCoco",
    "musecontrollite": "MuseControlLite",
    "musegran": "MuseGran",
    "musemorphose": "MuseMorphose",
    "music_transformer": "MusicTransformer",
    "musicgen_style": "AudioCraft",
    "musicldm": "MusicLDM",
    "musicon_gen": "MusiConGen",
    "musicvae": "MusicVAE",
    "mustango": "Mustango",
    "nnsvs": "NNSVS",
    "notagen": "NotaGen",
    "nsynth": "NSynth",
    "openmusic": "OpenMusic",
    "orpheus": "Orpheus",
    "prompt_singer": "PromptSinger",
    "rave": "RAVE",
    "rift_svc": "RIFTSVC",
    "rvc": "RVC",
    "rule_guided_music": "rule-guided-music",
    "samoye_svc": "SaMoyeSVC",
    "seedvc": "SeedVC",
    "songcomposer": "SongComposer",
    "songgen": "SongGen",
    "songgeneration": "SongGeneration",
    "sonicmaster": "SonicMaster",
    "stable_audio3": "stable-audio-3",
    "stable_audio_open": "stable-audio-tools",
    "stylesinger": "StyleSinger",
    "tangoflux": "TangoFlux",
    "tcsinger": "TCSinger",
    "text2score": "NotaGen",
    "themetransformer": "ThemeTransformer",
    "vampnet": "VampNet",
    "versband": "VersBand",
    "vidmuse": "VidMuse",
    "yingmusic_singer": "YingMusicSinger",
    "yue": "YuE",
    "yue2": "YuE2",
}

# Source trees that users provision outside the installed package. Multiple
# backend aliases may deliberately share one pinned checkout.
USER_PROVISIONED_VENDOR_DIRS = {
    "shao": "Shao",
    "hq_svc": "HQSVC",
    "songecho": "SongEcho",
    "yingmusic_singer_v1": "YingMusicSingerV1",
    "tango": "Tango",
    "tango2": "Tango",
}


def bundled_vendor_source(backend: str) -> Path | None:
    directory = BUNDLED_VENDOR_DIRS.get(backend)
    return bundled_auxiliary_source(directory) if directory else None


def bundled_auxiliary_source(directory: str) -> Path:
    installed = Path(__file__).resolve().parents[1] / "_vendor" / directory
    if installed.exists():
        return installed
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "pyproject.toml").is_file():
        checkout = repo_root / "vendor" / directory
        if checkout.exists():
            return checkout
    return installed


def provision_vendor_source(backend: str, *, root: str | Path) -> Path:
    """Clone a pinned user-owned backend source checkout without overwriting files."""
    source = VENDOR_SOURCES.get(backend)
    if source is None or source.revision is None:
        raise ConfigError(f"Backend {backend!r} has no pinned source provision record")
    if backend not in USER_PROVISIONED_VENDOR_DIRS:
        raise ConfigError(f"Installed vendor provisioning does not support backend {backend!r}")
    root_path = Path(root).expanduser().resolve()
    destination = root_path / USER_PROVISIONED_VENDOR_DIRS[backend]
    if destination.exists() or destination.is_symlink():
        raise ConfigError(
            f"Refusing to overwrite existing vendor source path: {destination}. "
            "Choose another --root or remove the directory after reviewing it."
        )
    try:
        root_path.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=root_path))
    except OSError as exc:
        raise ConfigError(f"Could not create vendor source staging directory under {root_path}: {exc}") from exc

    def commit_staging() -> None:
        if destination.exists() or destination.is_symlink():
            raise ConfigError(
                f"Refusing to overwrite existing vendor source path: {destination}. "
                "Choose another --root or remove the directory after reviewing it."
            )
        staging.rename(destination)

    if backend == "songecho":
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            raise ConfigError("huggingface-hub is required to provision SongEcho source") from exc
        files = SONGECHO_SOURCE_FILES
        try:
            for name, expected_sha in files.items():
                cached = Path(hf_hub_download(
                    repo_id="fundwotsai2001/Text-to-Music_control_family",
                    revision=source.revision, filename=name,
                ))
                content = cached.read_bytes()
                actual_sha = hashlib.sha256(content).hexdigest()
                if actual_sha != expected_sha:
                    raise ConfigError(f"Pinned SongEcho source digest mismatch for {name}: {actual_sha}")
                (staging / name).write_bytes(content)
            (staging / "SOURCE_PROVENANCE.json").write_text(
                __import__("json").dumps({"repository": source.repository, "revision": source.revision, "files": files}, indent=2),
                encoding="utf-8",
            )
            commit_staging()
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            raise ConfigError(f"Could not provision pinned SongEcho source at {destination}: {exc}") from exc
        return destination
    git = shutil.which("git")
    if git is None:
        shutil.rmtree(staging, ignore_errors=True)
        raise ConfigError(f"Git is required to provision {backend} source; install Git and retry")

    try:
        subprocess.run(
            [git, "clone", "--no-checkout", source.repository, str(staging)],
            check=True, capture_output=True, text=True, timeout=600,
        )
        subprocess.run(
            [git, "-C", str(staging), "checkout", "--detach", source.revision],
            check=True, capture_output=True, text=True, timeout=120,
        )
        resolved = subprocess.run(
            [git, "-C", str(staging), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        if resolved != source.revision:
            raise ConfigError(
                f"Provisioned {backend} checkout resolved to {resolved or '<empty>'}, expected {source.revision}"
            )
        commit_staging()
    except (OSError, subprocess.SubprocessError, ConfigError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise ConfigError(f"Could not provision pinned {backend} source at {destination}: {exc}") from exc
    return destination


def resolve_vendor_source(config) -> Path | None:
    target: Path | None = config.trainer.vendor_repo
    if config.trainer.backend == "deepafx_st":
        source_path = getattr(getattr(config, "deepafx_st", None), "source_path", None)
        if target is not None and source_path is not None:
            if Path(target).resolve() != Path(source_path).resolve():
                raise ConfigError(
                    "DeepAFx-ST trainer.vendor_repo and deepafx_st.source_path must "
                    "refer to the same pinned source checkout"
                )
        elif target is None and source_path is not None:
            target = Path(source_path)
            config.trainer.vendor_repo = target
    if config.trainer.backend == "tria":
        configured_source = getattr(getattr(config, "tria", None), "source_dir", None)
        source_path = Path(configured_source) if configured_source is not None else None
        if target is not None and source_path is not None and Path(target).resolve() != source_path.resolve():
            raise ConfigError("TRIA trainer.vendor_repo must refer to the provisioned source checkout")
        if target is None and source_path is not None:
            target = source_path
            config.trainer.vendor_repo = target
    if config.trainer.backend == "midigpt":
        provision_root = getattr(getattr(config, "midigpt", None), "source_dir", None)
        source_path = Path(provision_root) / "source" if provision_root is not None else None
        if target is not None and source_path is not None and Path(target).resolve() != source_path.resolve():
            raise ConfigError("MIDI-GPT trainer.vendor_repo must refer to the provisioned source checkout")
        if target is None and source_path is not None:
            target = source_path
            config.trainer.vendor_repo = target
    if config.trainer.backend == "mulacover":
        configured_source = getattr(getattr(config, "mulacover", None), "source_dir", None)
        source_path = Path(configured_source) if configured_source is not None else None
        if target is not None and source_path is not None and Path(target).resolve() != source_path.resolve():
            raise ConfigError(
                "MuLaCover trainer.vendor_repo and mulacover.source_dir must "
                "refer to the same pinned source checkout"
            )
        if target is None and source_path is not None:
            target = source_path
            config.trainer.vendor_repo = target
    if target is not None and target.is_dir() and any(target.iterdir()):
        return target
    bundled = bundled_vendor_source(config.trainer.backend)
    if (target is None or not target.exists()) and bundled is not None and bundled.is_dir() and any(bundled.iterdir()):
        config.trainer.vendor_repo = bundled
        return bundled
    return target


def verify_vendor_source(config) -> None:
    """Fail early when a backend's required source tree is absent.

    Bundled and provisioned backends resolve to their verified source tree;
    backends such as Shao require an explicitly supplied pinned checkout.
    """
    if config.trainer.backend == "yingmusic_singer" and config.yingmusic_singer.engine == "cpu":
        return
    target = resolve_vendor_source(config)
    if target is not None and target.is_dir() and any(target.iterdir()):
        return
    backend = config.trainer.backend
    if target is None:
        return
    source = VENDOR_SOURCES.get(backend)
    if backend in USER_PROVISIONED_VENDOR_DIRS:
        restore = f"Provision it with `arrietty vendors fetch --backend {backend} --root ./vendor`"
    elif source is not None:
        restore = f"Restore it with `python scripts/fetch_vendor_assets.py --only {backend}-source`"
    else:
        restore = "Restore it from a complete checkout of this repository"
    raise ConfigError(
        f"Backend source for '{backend}' is missing at {target}. "
        "No usable packaged or user-provided source is available; source is not downloaded during a run. "
        "Set trainer.vendor_repo to an existing backend source directory. "
        f"{restore}."
    )
