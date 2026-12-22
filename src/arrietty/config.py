from __future__ import annotations

from arrietty.config_base import ConfigError
from arrietty.configs.audio_diffusion import AudioDiffusionConfig
from arrietty.configs.audiocraft import AudioCraftConfig
from arrietty.configs.diffrhythm import DiffRhythmConfig
from arrietty.configs.musecontrol import MuseControlConfig
from arrietty.configs.versband import VersBandConfig
from arrietty.configs.midi_llm import MidiLlmConfig
from arrietty.configs.musemorphose import MuseMorphoseConfig
from arrietty.configs.anticipatory import AnticipatoryConfig
from arrietty.configs.dance_diffusion import DanceDiffusionConfig
from arrietty.configs.spectrogram_diffusion import SpectrogramDiffusionConfig
from arrietty.configs.coconet import CoconetConfig
from arrietty.configs.seedvc import SeedVcConfig
from arrietty.configs.textune import TextuneConfig
from arrietty.configs.melodyt5 import MelodyT5Config
from arrietty.configs.chatmusician import ChatMusicianConfig
from arrietty.configs.llambada import LlambadaConfig
from arrietty.configs.songcomposer import SongComposerConfig
from arrietty.configs.songecho import SongEchoConfig
from arrietty.configs.tangoflux import TangoFluxConfig
from arrietty.configs.lumina_t2music import LuminaT2MusicConfig
from arrietty.configs.audiox import AudioXConfig
from arrietty.configs.musegran import MuseGranConfig
from arrietty.configs.mlp_singer import MLPSingerConfig
from arrietty.configs.ddsp_svc import DDSPSVCConfig
from arrietty.configs.composers_assistant import ComposersAssistantConfig
from arrietty.configs.stylesinger import StyleSingerConfig
from arrietty.configs.anyaccomp import AnyAccompConfig
from arrietty.configs.lada_band import LadaBandConfig
from arrietty.configs.yingmusic_singer import YingMusicSingerConfig
from arrietty.configs.yingmusic_singer_v1 import YingMusicSingerV1Config
from arrietty.configs.ddsp_timbre import DDSPTimbreConfig
from arrietty.configs.midi_ddsp import MidiDDSPConfig
from arrietty.configs.ddsp_piano import DDSPPianoConfig
from arrietty.configs.prompt_singer import PromptSingerConfig
from arrietty.configs.musecoco import MuseCocoConfig
from arrietty.configs.m2ugen import M2UGenConfig
from arrietty.configs.rave import RAVEConfig
from arrietty.configs.rift_svc import RIFTSVCConfig
from arrietty.configs.hq_svc import HQSVCConfig
from arrietty.configs.samoye_svc import SaMoyeSVCConfig
from arrietty.configs.freesvc import FreeSVCConfig
from arrietty.configs.fish_diffusion import FishDiffusionConfig
from arrietty.configs.rvc import RVCConfig
from arrietty.configs.nnsvs import NNSVSConfig
from arrietty.configs.magenta_rnn import MagentaRNNConfig
from arrietty.configs.notochord import NotochordConfig
from arrietty.configs.midigpt import MidiGPTConfig
from arrietty.configs.tria import TriaConfig
from arrietty.configs.aria import AriaConfig
from arrietty.configs.moonbeam import MoonbeamConfig
from arrietty.configs.diffsinger import DiffSingerConfig
from arrietty.configs.phraseldm import PhraseLDMConfig
from arrietty.configs.rule_guided_music import RuleGuidedMusicConfig
from arrietty.configs.music_transformer import MusicTransformerConfig
from arrietty.configs.gansynth import GANSynthConfig
from arrietty.configs.nsynth import NSynthConfig
from arrietty.configs.jukebox import JukeboxConfig
from arrietty.configs.musika import MusikaConfig
from arrietty.configs.arranger import ArrangerConfig
from arrietty.configs.musicvae import MusicVAEConfig
from arrietty.configs.ming_omni_tts import MingOmniTTSConfig
from arrietty.configs.tcsinger import TCSingerConfig
from arrietty.configs.espnet_svs import ESPnetSVSConfig
from arrietty.configs.giantmusic import GiantMusicConfig
from arrietty.configs.orpheus import OrpheusConfig
from arrietty.configs.sonicmaster import SonicMasterConfig
from arrietty.configs.text2score import Text2ScoreConfig
from arrietty.configs.themetransformer import ThemeTransformerConfig
from arrietty.configs.tunesformer import TunesFormerConfig
from arrietty.configs.vampnet import VampNetConfig
from arrietty.configs.pop2piano import Pop2PianoConfig
from arrietty.configs.riffusion import RiffusionConfig
from arrietty.configs.mupt import MuptConfig
from arrietty.configs.notagen import NotaGenConfig
from arrietty.configs.musicldm import MusicLDMConfig
from arrietty.configs.vidmuse import VidMuseConfig
from arrietty.configs.generation import StableAudio3Config
from arrietty.configs.music import FunMusicConfig, MuseConfig, SongBloomConfig, YueConfig
from arrietty.configs.musicgen import MusicGenConfig
from arrietty.configs.openmusic import OpenMusicConfig
from arrietty.configs.mustango import MustangoConfig
from arrietty.configs.fluxmusic import FluxMusicConfig
from arrietty.configs.songgen import SongGenConfig
from arrietty.configs.yue2 import Yue2Config
from arrietty.configs.mulacover import MuLaCoverConfig
from arrietty.config_run import RunConfig
from arrietty.configs.io import dump_run_config, load_run_config
from arrietty.configs.training import AcestepConfig, DatasetConfig, LoraConfig, TrainerConfig

__all__ = [
    "AcestepConfig",
    "AudioDiffusionConfig",
    "AudioCraftConfig",
    "DiffRhythmConfig",
    "ConfigError",
    "FunMusicConfig",
    "DatasetConfig",
    "LoraConfig",
    "RunConfig",
    "SongBloomConfig",
    "MuseConfig",
    "MuseControlConfig",
    "NotochordConfig",
    "AriaConfig",
    "MoonbeamConfig",
    "DiffSingerConfig",
    "PhraseLDMConfig",
    "RuleGuidedMusicConfig",
    "VersBandConfig",
    "NotaGenConfig",
    "MusicLDMConfig",
    "LuminaT2MusicConfig",
    "MuseGranConfig",
    "VidMuseConfig",
    "MusicGenConfig",
    "OpenMusicConfig",
    "MustangoConfig",
    "FluxMusicConfig",
    "SongGenConfig",
    "StableAudio3Config",
    "TrainerConfig",
    "YueConfig",
    "Yue2Config",
    "MidiLlmConfig",
    "MuseMorphoseConfig",
    "AnticipatoryConfig",
    "DanceDiffusionConfig",
    "SpectrogramDiffusionConfig",
    "CoconetConfig",
    "SeedVcConfig",
    "TextuneConfig",
    "MelodyT5Config",
    "ChatMusicianConfig",
    "LlambadaConfig",
    "SongComposerConfig",
    "SongEchoConfig",
    "TangoFluxConfig",
    "AudioXConfig",
    "MLPSingerConfig",
    "DDSPSVCConfig",
    "ComposersAssistantConfig",
    "StyleSingerConfig",
    "AnyAccompConfig",
    "LadaBandConfig",
    "YingMusicSingerConfig",
    "YingMusicSingerV1Config",
    "DDSPTimbreConfig",
    "MidiDDSPConfig",
    "DDSPPianoConfig",
    "PromptSingerConfig",
    "MuseCocoConfig",
    "M2UGenConfig",
    "RAVEConfig",
    "RIFTSVCConfig",
    "HQSVCConfig",
    "SaMoyeSVCConfig",
    "FreeSVCConfig",
    "FishDiffusionConfig",
    "RVCConfig",
    "NNSVSConfig",
    "MagentaRNNConfig",
    "MidiGPTConfig",
    "TriaConfig",
    "MusicTransformerConfig",
    "GANSynthConfig",
    "NSynthConfig",
    "JukeboxConfig",
    "MusikaConfig",
    "ArrangerConfig",
    "MusicVAEConfig",
    "MingOmniTTSConfig",
    "TCSingerConfig",
    "ESPnetSVSConfig",
    "GiantMusicConfig",
    "OrpheusConfig",
    "SonicMasterConfig",
    "Text2ScoreConfig",
    "ThemeTransformerConfig",
    "TunesFormerConfig",
    "VampNetConfig",
    "Pop2PianoConfig",
    "RiffusionConfig",
    "MuptConfig",
    "MuLaCoverConfig",
    "dump_run_config",
    "load_run_config",
]
