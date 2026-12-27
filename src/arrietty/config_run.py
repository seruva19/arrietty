from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from arrietty.backend_manifest import BACKEND_MANIFESTS, ConfigSpec
from arrietty.config_base import ConfigError, _coerce_path
from arrietty.checkpoint_catalog import VARIANT_REPOS
from arrietty.configs.audio_diffusion import AudioDiffusionConfig, validate_audio_diffusion_config
from arrietty.configs.audiocraft import AudioCraftConfig, validate_audiocraft_config
from arrietty.configs.diffrhythm import DiffRhythmConfig, validate_diffrhythm_config
from arrietty.configs.stable_audio_open import StableAudioOpenConfig, validate_stable_audio_open_config
from arrietty.configs.musecontrol import MuseControlConfig, validate_musecontrol_config
from arrietty.configs.versband import VersBandConfig, validate_versband_config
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
from arrietty.configs.audio_midi import AudioMidiConfig
from arrietty.configs.music_captioning import MusicCaptioningConfig
from arrietty.configs.magenta_rt import MagentaRtConfig
from arrietty.configs.anyaccomp import AnyAccompConfig
from arrietty.configs.lada_band import LadaBandConfig
from arrietty.configs.musicon_gen import MusiConGenConfig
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
from arrietty.configs.tria import TriaConfig, validate_tria_config
from arrietty.configs.aria import AriaConfig
from arrietty.configs.moonbeam import MoonbeamConfig
from arrietty.configs.diffsinger import DiffSingerConfig
from arrietty.configs.folkrnn import FolkRNNConfig, validate_folkrnn_config
from arrietty.configs.ezaudio import EzAudioConfig
from arrietty.configs.deepafx_st import DeepAFxSTConfig, validate_deepafx_st_config
from arrietty.configs.ultimate_drums import UltimateDrumsConfig, validate_ultimate_drums_config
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
from arrietty.configs.notagen import NotaGenConfig, validate_notagen_config
from arrietty.configs.musicldm import MusicLDMConfig, validate_musicldm_config
from arrietty.configs.eval import EvalConfig
from arrietty.configs.generation import (DiffRhythm2Config, HeartlibConfig, ShaoConfig,
                                         SongGenerationConfig, StableAudio3Config, validate_generation_backend)
from arrietty.configs.music import FunMusicConfig, MuseConfig, SongBloomConfig, YueConfig, validate_yue_reference
from arrietty.configs.musicgen import MusicGenConfig
from arrietty.configs.openmusic import OpenMusicConfig, validate_openmusic_config
from arrietty.configs.mustango import MustangoConfig, validate_mustango_config
from arrietty.configs.fluxmusic import FluxMusicConfig, validate_fluxmusic_config
from arrietty.configs.songgen import SongGenConfig
from arrietty.configs.yue2 import Yue2Config, validate_yue2
from arrietty.configs.minimax_music3 import MiniMaxMusic3Config
from arrietty.configs.acemusic_flash import AceMusicFlashConfig, validate_acemusic_flash_config
from arrietty.configs.mulacover import MuLaCoverConfig, validate_mulacover_config
from arrietty.configs.vidmuse import VidMuseConfig
from arrietty.configs.quality import QualityConfig
from arrietty.configs.few_shot import FewShotPolicy
from arrietty.configs.music_policies import VOCAL_BACKENDS, VocalOptions, MultiLoraStack, RewardPolicy, PreferencePolicy, music_policies
from arrietty.configs.training import AcestepConfig, DatasetConfig, LoraConfig, TrainerConfig
from arrietty.training.optimization_capabilities import (
    optimization_capabilities,
    supports_encoder_offload,
    supports_frozen_quantization,
    supports_phase_cpu_offload,
    supports_transformer_block_swap,
)
from arrietty.training.resume_capabilities import validate_resume_support
from arrietty.configs.serialization import run_config_to_dict
# Stable public re-exports retained for compatibility with existing imports.
from arrietty.configs.io import dump_run_config, load_run_config  # noqa: F401

BACKEND_CONFIG_SPECS: dict[str, ConfigSpec] = {
    backend: manifest.config_spec
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.config_spec is not None
}
BACKEND_CONFIG_SECTIONS: dict[str, str] = {
    backend: spec.section for backend, spec in BACKEND_CONFIG_SPECS.items()
}
DEFERRED_AUDIO_INPUT_BACKENDS: frozenset[str] = frozenset(
    backend for backend, spec in BACKEND_CONFIG_SPECS.items()
    if spec.deferred_audio_input
)
DATASET_OPTIONAL_BACKENDS: frozenset[str] = frozenset(
    backend for backend, spec in BACKEND_CONFIG_SPECS.items()
    if spec.dataset_optional
)


def config_section_for_backend(backend: str) -> str:
    """Return the RunConfig attribute name holding ``backend``'s typed configuration."""
    return BACKEND_CONFIG_SECTIONS.get(backend, backend)


@dataclass(slots=True)
class RunConfig:
    project_name: str
    output_dir: Path
    run_mode: str = "train"
    eval: EvalConfig = field(default_factory=EvalConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig())
    trainer: TrainerConfig = field(default_factory=lambda: TrainerConfig(checkpoints_dir=Path(".")))
    lora: LoraConfig = field(default_factory=LoraConfig)
    acestep: AcestepConfig = field(default_factory=AcestepConfig)
    songbloom: SongBloomConfig = field(default_factory=SongBloomConfig)
    yue: YueConfig = field(default_factory=YueConfig)
    yue2: Yue2Config = field(default_factory=Yue2Config)
    funmusic: FunMusicConfig = field(default_factory=FunMusicConfig)
    muse: MuseConfig = field(default_factory=MuseConfig)
    songgeneration: SongGenerationConfig = field(default_factory=SongGenerationConfig)
    diffrhythm2: DiffRhythm2Config = field(default_factory=DiffRhythm2Config)
    heartlib: HeartlibConfig = field(default_factory=HeartlibConfig)
    mulacover: MuLaCoverConfig = field(default_factory=MuLaCoverConfig)
    shao: ShaoConfig = field(default_factory=ShaoConfig)
    stable_audio3: StableAudio3Config = field(default_factory=StableAudio3Config)
    musicgen: MusicGenConfig = field(default_factory=MusicGenConfig)
    songgen: SongGenConfig = field(default_factory=SongGenConfig)
    openmusic: OpenMusicConfig = field(default_factory=OpenMusicConfig)
    mustango: MustangoConfig = field(default_factory=MustangoConfig)
    fluxmusic: FluxMusicConfig = field(default_factory=FluxMusicConfig)
    audio_diffusion: AudioDiffusionConfig = field(default_factory=AudioDiffusionConfig)
    audiocraft: AudioCraftConfig = field(default_factory=AudioCraftConfig)
    diffrhythm: DiffRhythmConfig = field(default_factory=DiffRhythmConfig)
    stable_audio_open: StableAudioOpenConfig = field(default_factory=StableAudioOpenConfig)
    musecontrol: MuseControlConfig = field(default_factory=MuseControlConfig)
    versband: VersBandConfig = field(default_factory=VersBandConfig)
    notagen: NotaGenConfig = field(default_factory=NotaGenConfig)
    midi_llm: MidiLlmConfig = field(default_factory=MidiLlmConfig)
    mupt: MuptConfig = field(default_factory=MuptConfig)
    musemorphose: MuseMorphoseConfig = field(default_factory=MuseMorphoseConfig)
    riffusion: RiffusionConfig = field(default_factory=RiffusionConfig)
    pop2piano: Pop2PianoConfig = field(default_factory=Pop2PianoConfig)
    anticipatory: AnticipatoryConfig = field(default_factory=AnticipatoryConfig)
    dance_diffusion: DanceDiffusionConfig = field(default_factory=DanceDiffusionConfig)
    spectrogram_diffusion: SpectrogramDiffusionConfig = field(default_factory=SpectrogramDiffusionConfig)
    vampnet: VampNetConfig = field(default_factory=VampNetConfig)
    coconet: CoconetConfig = field(default_factory=CoconetConfig)
    seedvc: SeedVcConfig = field(default_factory=SeedVcConfig)
    textune: TextuneConfig = field(default_factory=TextuneConfig)
    tunesformer: TunesFormerConfig = field(default_factory=TunesFormerConfig)
    themetransformer: ThemeTransformerConfig = field(default_factory=ThemeTransformerConfig)
    melodyt5: MelodyT5Config = field(default_factory=MelodyT5Config)
    text2score: Text2ScoreConfig = field(default_factory=Text2ScoreConfig)
    sonicmaster: SonicMasterConfig = field(default_factory=SonicMasterConfig)
    orpheus: OrpheusConfig = field(default_factory=OrpheusConfig)
    giantmusic: GiantMusicConfig = field(default_factory=GiantMusicConfig)
    chatmusician: ChatMusicianConfig = field(default_factory=ChatMusicianConfig)
    llambada: LlambadaConfig = field(default_factory=LlambadaConfig)
    songcomposer: SongComposerConfig = field(default_factory=SongComposerConfig)
    songecho: SongEchoConfig = field(default_factory=SongEchoConfig)
    tangoflux: TangoFluxConfig = field(default_factory=TangoFluxConfig)
    lumina_t2music: LuminaT2MusicConfig = field(default_factory=LuminaT2MusicConfig)
    audiox: AudioXConfig = field(default_factory=AudioXConfig)
    musegran: MuseGranConfig = field(default_factory=MuseGranConfig)
    mlp_singer: MLPSingerConfig = field(default_factory=MLPSingerConfig)
    ddsp_svc: DDSPSVCConfig = field(default_factory=DDSPSVCConfig)
    composers_assistant: ComposersAssistantConfig = field(default_factory=ComposersAssistantConfig)
    stylesinger: StyleSingerConfig = field(default_factory=StyleSingerConfig)
    audio_midi: AudioMidiConfig = field(default_factory=AudioMidiConfig)
    music_captioning: MusicCaptioningConfig = field(default_factory=MusicCaptioningConfig)
    magenta_rt: MagentaRtConfig = field(default_factory=MagentaRtConfig)
    anyaccomp: AnyAccompConfig = field(default_factory=AnyAccompConfig)
    lada_band: LadaBandConfig = field(default_factory=LadaBandConfig)
    musicon_gen: MusiConGenConfig = field(default_factory=MusiConGenConfig)
    yingmusic_singer: YingMusicSingerConfig = field(default_factory=YingMusicSingerConfig)
    yingmusic_singer_v1: YingMusicSingerV1Config = field(default_factory=YingMusicSingerV1Config)
    ddsp_timbre: DDSPTimbreConfig = field(default_factory=DDSPTimbreConfig)
    midi_ddsp: MidiDDSPConfig = field(default_factory=MidiDDSPConfig)
    ddsp_piano: DDSPPianoConfig = field(default_factory=DDSPPianoConfig)
    prompt_singer: PromptSingerConfig = field(default_factory=PromptSingerConfig)
    musecoco: MuseCocoConfig = field(default_factory=MuseCocoConfig)
    m2ugen: M2UGenConfig = field(default_factory=M2UGenConfig)
    rave: RAVEConfig = field(default_factory=RAVEConfig)
    rift_svc: RIFTSVCConfig = field(default_factory=RIFTSVCConfig)
    hq_svc: HQSVCConfig = field(default_factory=HQSVCConfig)
    samoye_svc: SaMoyeSVCConfig = field(default_factory=SaMoyeSVCConfig)
    freesvc: FreeSVCConfig = field(default_factory=FreeSVCConfig)
    fish_diffusion: FishDiffusionConfig = field(default_factory=FishDiffusionConfig)
    rvc: RVCConfig = field(default_factory=RVCConfig)
    nnsvs: NNSVSConfig = field(default_factory=NNSVSConfig)
    magenta_rnn: MagentaRNNConfig = field(default_factory=MagentaRNNConfig)
    notochord: NotochordConfig = field(default_factory=NotochordConfig)
    midigpt: MidiGPTConfig = field(default_factory=MidiGPTConfig)
    tria: TriaConfig = field(default_factory=TriaConfig)
    aria: AriaConfig = field(default_factory=AriaConfig)
    moonbeam: MoonbeamConfig = field(default_factory=MoonbeamConfig)
    diffsinger: DiffSingerConfig = field(default_factory=DiffSingerConfig)
    folkrnn: FolkRNNConfig = field(default_factory=FolkRNNConfig)
    ezaudio: EzAudioConfig = field(default_factory=EzAudioConfig)
    deepafx_st: DeepAFxSTConfig = field(default_factory=DeepAFxSTConfig)
    ultimate_drums: UltimateDrumsConfig = field(default_factory=UltimateDrumsConfig)
    phraseldm: PhraseLDMConfig = field(default_factory=PhraseLDMConfig)
    rule_guided_music: RuleGuidedMusicConfig = field(default_factory=RuleGuidedMusicConfig)
    music_transformer: MusicTransformerConfig = field(default_factory=MusicTransformerConfig)
    gansynth: GANSynthConfig = field(default_factory=GANSynthConfig)
    nsynth: NSynthConfig = field(default_factory=NSynthConfig)
    jukebox: JukeboxConfig = field(default_factory=JukeboxConfig)
    musika: MusikaConfig = field(default_factory=MusikaConfig)
    arranger: ArrangerConfig = field(default_factory=ArrangerConfig)
    musicvae: MusicVAEConfig = field(default_factory=MusicVAEConfig)
    ming_omni_tts: MingOmniTTSConfig = field(default_factory=MingOmniTTSConfig)
    tcsinger: TCSingerConfig = field(default_factory=TCSingerConfig)
    espnet_svs: ESPnetSVSConfig = field(default_factory=ESPnetSVSConfig)
    musicldm: MusicLDMConfig = field(default_factory=MusicLDMConfig)
    minimax_music3: MiniMaxMusic3Config = field(default_factory=MiniMaxMusic3Config)
    acemusic_flash: AceMusicFlashConfig = field(default_factory=AceMusicFlashConfig)
    vidmuse: VidMuseConfig = field(default_factory=VidMuseConfig)
    source_path: Path | None = None
    multilora_stack: MultiLoraStack | None = None
    vocal_options: VocalOptions | None = None
    reward_scorer: RewardPolicy | None = None
    preference_rl: PreferencePolicy | None = None
    few_shot: FewShotPolicy | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, source_path: Path | None = None, base_dir: Path | None = None, validate: bool = True) -> "RunConfig":
        run_mode = str(payload.get("run_mode", "train"))
        required = {"project_name", "output_dir"}
        if run_mode == "train":
            required |= {"dataset", "trainer"}
        missing = sorted(key for key in required if key not in payload)
        if missing:
            raise ConfigError("Missing required field(s): " + ", ".join(missing))

        base_dir = base_dir.resolve() if base_dir is not None else (source_path.parent if source_path is not None else Path.cwd())
        output_dir = _coerce_path(payload["output_dir"], base_dir=base_dir)
        assert output_dir is not None
        trainer = TrainerConfig.from_dict(payload.get("trainer"), base_dir=base_dir)
        policies = music_policies(payload, base_dir)
        flash = payload.get("acemusic_flash")
        lora = LoraConfig.from_dict(payload.get("lora"))
        lora.validate_loraplus(trainer.backend)
        if trainer.backend == "acemusic_flash":
            from dataclasses import asdict

            flash = dict(flash or {})
            section_mode = flash.get("grpo_mode")
            for policy in policies.values():
                flash.update(asdict(policy))
            # Shared defaults must not hide an unsupported explicit Flash request.
            if section_mode == "tempflow_grpo":
                flash["grpo_mode"] = section_mode
            # Explicit native adapter controls opt in, leaving legacy backend settings intact otherwise.
            if lora.adapter_kind != "lora":
                flash["adapter_type"] = "dora_rows" if lora.adapter_kind == "dora" else lora.adapter_kind
            if lora.block_scope != "all":
                flash["b_lora_preset"] = lora.block_scope
            if lora.use_rslora:
                flash["use_rslora"] = True
            if lora.init_mode != "default":
                flash["init_mode"] = lora.init_mode
            defaults = LoraConfig()
            for suffix in ("lr_ratio", "scope", "lr_embedding", "fail_if_unsupported"):
                key = "loraplus_" + suffix
                if getattr(lora, key) != getattr(defaults, key):
                    flash.setdefault("lora_plus_" + suffix, getattr(lora, key))
            if lora.ema_mode == "power" and not flash.get("edm2_ema_sigma"):
                flash["edm2_ema_sigma"] = lora.ema_power
            if lora.anchor_alpha:
                flash["anchor_alpha"] = lora.anchor_alpha
            if lora.dop_enabled and not flash.get("dop_weight"):
                flash["dop_weight"] = 1.0
            if lora.fisher_ppx_enabled and not lora.fisher_rank_map and not flash.get("fisher_rank_map"):
                flash["fisher_sensitivity_batches"] = flash.get("fisher_sensitivity_batches") or 1
        config = cls(
            **policies,
            project_name=str(payload["project_name"]),
            output_dir=output_dir,
            run_mode=run_mode,
            eval=EvalConfig.from_dict(payload.get("eval"), base_dir=base_dir),
            quality=QualityConfig.from_dict(payload.get("quality"), legacy_eval=payload.get("eval")),
            dataset=DatasetConfig.from_dict(payload.get("dataset"), base_dir=base_dir),
            trainer=trainer,
            lora=lora,
            acestep=AcestepConfig.from_dict(payload.get("acestep"), base_dir=base_dir),
            songbloom=SongBloomConfig.from_dict(payload.get("songbloom"), base_dir=base_dir),
            yue=YueConfig.from_dict(payload.get("yue"), base_dir=base_dir),
            yue2=Yue2Config.from_dict(payload.get("yue2"), base_dir=base_dir),
            funmusic=FunMusicConfig.from_dict(payload.get("funmusic"), base_dir=base_dir),
            muse=MuseConfig.from_dict(payload.get("muse"), base_dir=base_dir),
            songgeneration=SongGenerationConfig.from_dict(payload.get("songgeneration"), base_dir=base_dir),
            diffrhythm2=DiffRhythm2Config.from_dict(payload.get("diffrhythm2"), base_dir=base_dir),
            heartlib=HeartlibConfig.from_dict(payload.get("heartlib"), base_dir=base_dir),
            mulacover=MuLaCoverConfig.from_dict(payload.get("mulacover"), base_dir=base_dir),
            shao=ShaoConfig.from_dict(payload.get("shao"), base_dir=base_dir),
            stable_audio3=StableAudio3Config.from_dict(payload.get("stable_audio3"), base_dir=base_dir),
            musicgen=MusicGenConfig.from_dict(payload.get("musicgen")),
            songgen=SongGenConfig.from_dict(payload.get("songgen")),
            openmusic=OpenMusicConfig.from_dict(payload.get("openmusic")),
            mustango=MustangoConfig.from_dict(payload.get("mustango")),
            fluxmusic=FluxMusicConfig.from_dict(payload.get("fluxmusic")),
            audio_diffusion=AudioDiffusionConfig.from_dict(payload.get("audio_diffusion")),
            audiocraft=AudioCraftConfig.from_dict(payload.get("audiocraft")),
            diffrhythm=DiffRhythmConfig.from_dict(payload.get("diffrhythm")),
            stable_audio_open=StableAudioOpenConfig.from_dict(payload.get("stable_audio_open")),
            musecontrol=MuseControlConfig.from_dict(payload.get("musecontrol")),
            versband=VersBandConfig.from_dict(payload.get("versband"), base_dir=base_dir),
            notagen=NotaGenConfig.from_dict(payload.get("notagen"), base_dir=base_dir),
            midi_llm=MidiLlmConfig.from_dict(payload.get("midi_llm"), base_dir=base_dir),
            mupt=MuptConfig.from_dict(payload.get("mupt"), base_dir=base_dir),
            musemorphose=MuseMorphoseConfig.from_dict(payload.get("musemorphose"), base_dir=base_dir),
            riffusion=RiffusionConfig.from_dict(payload.get("riffusion"), base_dir=base_dir),
            pop2piano=Pop2PianoConfig.from_dict(payload.get("pop2piano"), base_dir=base_dir),
            anticipatory=AnticipatoryConfig.from_dict(payload.get("anticipatory"), base_dir=base_dir),
            dance_diffusion=DanceDiffusionConfig.from_dict(payload.get("dance_diffusion"), base_dir=base_dir),
            spectrogram_diffusion=SpectrogramDiffusionConfig.from_dict(payload.get("spectrogram_diffusion"), base_dir=base_dir),
            vampnet=VampNetConfig.from_dict(payload.get("vampnet"), base_dir=base_dir),
            coconet=CoconetConfig.from_dict(payload.get("coconet"), base_dir=base_dir),
            seedvc=SeedVcConfig.from_dict(payload.get("seedvc"), base_dir=base_dir),
            textune=TextuneConfig.from_dict(payload.get("textune"), base_dir=base_dir),
            tunesformer=TunesFormerConfig.from_dict(payload.get("tunesformer"), base_dir=base_dir),
            themetransformer=ThemeTransformerConfig.from_dict(payload.get("themetransformer"), base_dir=base_dir),
            melodyt5=MelodyT5Config.from_dict(payload.get("melodyt5"), base_dir=base_dir),
            text2score=Text2ScoreConfig.from_dict(payload.get("text2score"), base_dir=base_dir),
            sonicmaster=SonicMasterConfig.from_dict(payload.get("sonicmaster"), base_dir=base_dir),
            orpheus=OrpheusConfig.from_dict(payload.get("orpheus"), base_dir=base_dir),
            giantmusic=GiantMusicConfig.from_dict(payload.get("giantmusic"), base_dir=base_dir),
            chatmusician=ChatMusicianConfig.from_dict(payload.get("chatmusician"), base_dir=base_dir),
            llambada=LlambadaConfig.from_dict(payload.get("llambada"), base_dir=base_dir),
            songcomposer=SongComposerConfig.from_dict(payload.get("songcomposer"), base_dir=base_dir),
            songecho=SongEchoConfig.from_dict(payload.get("songecho"), base_dir=base_dir),
            tangoflux=TangoFluxConfig.from_dict(payload.get("tangoflux"), base_dir=base_dir),
            lumina_t2music=LuminaT2MusicConfig.from_dict(payload.get("lumina_t2music"), base_dir=base_dir),
            audiox=AudioXConfig.from_dict(payload.get("audiox"), base_dir=base_dir),
            musegran=MuseGranConfig.from_dict(payload.get("musegran"), base_dir=base_dir),
            mlp_singer=MLPSingerConfig.from_dict(payload.get("mlp_singer"), base_dir=base_dir),
            ddsp_svc=DDSPSVCConfig.from_dict(payload.get("ddsp_svc"), base_dir=base_dir),
            composers_assistant=ComposersAssistantConfig.from_dict(payload.get("composers_assistant"), base_dir=base_dir),
            stylesinger=StyleSingerConfig.from_dict(payload.get("stylesinger"), base_dir=base_dir),
            audio_midi=AudioMidiConfig.from_dict(payload.get("audio_midi"), base_dir=base_dir),
            music_captioning=MusicCaptioningConfig.from_dict(
                payload.get("music_captioning"), base_dir=base_dir, backend=trainer.backend, variant=trainer.model_variant,
            ),
            magenta_rt=MagentaRtConfig.from_dict(payload.get("magenta_rt"), base_dir=base_dir),
            anyaccomp=AnyAccompConfig.from_dict(payload.get("anyaccomp"), base_dir=base_dir),
            lada_band=LadaBandConfig.from_dict(payload.get("lada_band"), base_dir=base_dir),
            musicon_gen=MusiConGenConfig.from_dict(payload.get("musicon_gen")),
            yingmusic_singer=YingMusicSingerConfig.from_dict(payload.get("yingmusic_singer"), base_dir=base_dir),
            yingmusic_singer_v1=YingMusicSingerV1Config.from_dict(payload.get("yingmusic_singer_v1"), base_dir=base_dir),
            ddsp_timbre=DDSPTimbreConfig.from_dict(payload.get("ddsp_timbre"), base_dir=base_dir),
            midi_ddsp=MidiDDSPConfig.from_dict(payload.get("midi_ddsp"), base_dir=base_dir),
            ddsp_piano=DDSPPianoConfig.from_dict(payload.get("ddsp_piano"), base_dir=base_dir),
            prompt_singer=PromptSingerConfig.from_dict(payload.get("prompt_singer"), base_dir=base_dir),
            musecoco=MuseCocoConfig.from_dict(payload.get("musecoco"), base_dir=base_dir),
            m2ugen=M2UGenConfig.from_dict(payload.get("m2ugen"), base_dir=base_dir),
            rave=RAVEConfig.from_dict(payload.get("rave"), base_dir=base_dir),
            rift_svc=RIFTSVCConfig.from_dict(payload.get("rift_svc"), base_dir=base_dir),
            hq_svc=HQSVCConfig.from_dict(payload.get("hq_svc"), base_dir=base_dir),
            samoye_svc=SaMoyeSVCConfig.from_dict(payload.get("samoye_svc"), base_dir=base_dir),
            freesvc=FreeSVCConfig.from_dict(payload.get("freesvc"), base_dir=base_dir),
            fish_diffusion=FishDiffusionConfig.from_dict(payload.get("fish_diffusion"), base_dir=base_dir),
            rvc=RVCConfig.from_dict(payload.get("rvc"), base_dir=base_dir),
            nnsvs=NNSVSConfig.from_dict(payload.get("nnsvs"), base_dir=base_dir),
            magenta_rnn=MagentaRNNConfig.from_dict(payload.get("magenta_rnn"), base_dir=base_dir),
            notochord=NotochordConfig.from_dict(payload.get("notochord"), base_dir=base_dir),
            midigpt=MidiGPTConfig.from_dict(payload.get("midigpt"), base_dir=base_dir),
            tria=TriaConfig.from_dict(payload.get("tria"), base_dir=base_dir),
            aria=AriaConfig.from_dict(payload.get("aria"), base_dir=base_dir),
            moonbeam=MoonbeamConfig.from_dict(payload.get("moonbeam"), base_dir=base_dir),
            diffsinger=DiffSingerConfig.from_dict(payload.get("diffsinger"), base_dir=base_dir),
            folkrnn=FolkRNNConfig.from_dict(payload.get("folkrnn"), base_dir=base_dir),
            ezaudio=EzAudioConfig.from_dict(payload.get("ezaudio"), base_dir=base_dir),
            deepafx_st=DeepAFxSTConfig.from_dict(payload.get("deepafx_st"), base_dir=base_dir),
            ultimate_drums=UltimateDrumsConfig.from_dict(payload.get("ultimate_drums"), base_dir=base_dir),
            phraseldm=PhraseLDMConfig.from_dict(payload.get("phraseldm"), base_dir=base_dir),
            rule_guided_music=RuleGuidedMusicConfig.from_dict(payload.get("rule_guided_music"), base_dir=base_dir),
            music_transformer=MusicTransformerConfig.from_dict(payload.get("music_transformer"), base_dir=base_dir),
            gansynth=GANSynthConfig.from_dict(payload.get("gansynth"), base_dir=base_dir),
            nsynth=NSynthConfig.from_dict(payload.get("nsynth"), base_dir=base_dir),
            jukebox=JukeboxConfig.from_dict(payload.get("jukebox")),
            musika=MusikaConfig.from_dict(payload.get("musika"), base_dir=base_dir),
            arranger=ArrangerConfig.from_dict(payload.get("arranger"), base_dir=base_dir),
            musicvae=MusicVAEConfig.from_dict(payload.get("musicvae"), base_dir=base_dir),
            ming_omni_tts=MingOmniTTSConfig.from_dict(payload.get("ming_omni_tts"), base_dir=base_dir),
            tcsinger=TCSingerConfig.from_dict(payload.get("tcsinger"), base_dir=base_dir),
            espnet_svs=ESPnetSVSConfig.from_dict(payload.get("espnet_svs"), base_dir=base_dir),
            musicldm=MusicLDMConfig.from_dict(payload.get("musicldm")),
            minimax_music3=MiniMaxMusic3Config.from_dict(payload.get("minimax_music3"), base_dir=base_dir),
            acemusic_flash=AceMusicFlashConfig.from_dict(flash, base_dir=base_dir),
            vidmuse=VidMuseConfig.from_dict(payload.get("vidmuse"), base_dir=base_dir),
            source_path=source_path.resolve() if source_path is not None else None,
        )
        if trainer.backend == "acemusic_flash":
            config.acemusic_flash._targets_explicit = "target_modules" in (payload.get("lora") or {})
        if validate:
            config.validate()
        return config
    def validate(self, *, deferred_audio_input: bool = False) -> None:
        from arrietty.configs.music_policies import DIFFUSION_BACKENDS

        if self.trainer.backend in DIFFUSION_BACKENDS and self.audio_diffusion.apg_enabled:
            raise ConfigError("audio_diffusion samplers do not support apg_enabled")
        if self.eval.prompt_suite is not None:
            self._validate_prompt_suite()
            return
        if self.quality.audio_minimum_seconds < 0 or self.quality.audio_minimum_rms < 0:
            raise ConfigError("audio quality minimum thresholds must be non-negative")
        if self.quality.audio_maximum_peak <= 0:
            raise ConfigError("quality.audio_maximum_peak must be positive")
        if self.quality.adapter_minimum_bytes < 0:
            raise ConfigError("quality.adapter_minimum_bytes must be non-negative")
        if self.trainer.backend == "fluxmusic":
            from arrietty.configs.fluxmusic import require_fluxmusic_weights

            require_fluxmusic_weights(self.trainer.model_variant)
        self._skip_unsupported_optimizations()
        if self.run_mode == "generate":
            if (self.trainer.offload_encoder and self.trainer.offload_encoder_fail_if_unsupported
                    and not supports_encoder_offload(self.trainer.backend, self.run_mode)):
                raise ConfigError(f"{self.trainer.backend} does not implement encoder offload for generate runs")
            self._validate_generate(deferred_audio_input=deferred_audio_input)
            return
        self._validate_train()
        self._validate_inference_search()

    def _skip_unsupported_optimizations(self) -> None:
        """Resolve explicitly non-strict optional controls before backend checks.

        Invalid values remain intact for ordinary schema validation. Unsupported
        controls are disabled rather than passed to backends which cannot honor them.
        """
        import warnings

        from arrietty.block_swap_config import block_swap_requested

        trainer = self.trainer
        backend = trainer.backend
        capabilities = optimization_capabilities(backend)

        def skipped(name: str) -> None:
            warnings.warn(f"{backend} does not support {name} for {self.run_mode} runs; skipping it", UserWarning, stacklevel=3)

        if (trainer.gradient_checkpointing and not trainer.gradient_checkpointing_fail_if_unsupported
                and (self.run_mode != "train" or not capabilities.gradient_checkpointing)):
            skipped("gradient checkpointing")
            trainer.gradient_checkpointing = False
        if (trainer.offload_encoder and not trainer.offload_encoder_fail_if_unsupported
                and not supports_encoder_offload(backend, self.run_mode)):
            skipped("encoder offload")
            trainer.offload_encoder = False
        if (trainer.quantization_mode in {"int8", "nf4", "convrot8", "fp8_scaled"}
                and trainer.quantize_frozen_only and not trainer.quantization_fail_if_unsupported
                and not supports_frozen_quantization(backend, trainer.quantization_mode, self.run_mode)):
            skipped(f"frozen-weight {trainer.quantization_mode} quantization")
            trainer.quantization_mode = "none"
        if (trainer.phase_offload_mode == "cpu" and not trainer.phase_offload_fail_if_unsupported
                and not supports_phase_cpu_offload(backend, self.run_mode)):
            skipped("phase CPU offload")
            trainer.phase_offload_mode = "none"
        if (trainer.block_swap_count >= 0 and trainer.block_swap_resident_blocks >= -1
                and 0.0 <= trainer.block_swap_resident_fraction <= 1.0
                and block_swap_requested(self) and not trainer.block_swap_fail_if_unsupported
                and not supports_transformer_block_swap(backend, self.run_mode)):
            skipped("transformer block swapping")
            trainer.block_swap_count = 0
            trainer.block_swap_resident_blocks = -1
            trainer.block_swap_resident_fraction = 1.0

    def _validate_prompt_suite(self) -> None:
        from dataclasses import replace
        from arrietty.prompt_suites import PromptSuite, compile_prompt_suite

        suite = self.eval.prompt_suite
        if not isinstance(suite, PromptSuite):
            raise ConfigError("eval.prompt_suite must be a validated PromptSuite")
        base = self.eval.prompt_suite_base_dir
        if base is not None and (not isinstance(base, Path) or not base.is_absolute()):
            raise ConfigError("eval.prompt_suite_base_dir must be an absolute path")
        compiled = compile_prompt_suite(suite, backend=self.trainer.backend)
        # The whole suite is compiled and capability-gated before backend
        # validators run. Validate each case on an isolated scalar copy; never
        # install a first case into the actual config. Missing numeric values
        # use scalar values only for validation, not as a budget claim.
        for case in compiled.cases:
            reference = None
            if case.reference_audio is not None:
                reference = Path(case.reference_audio).expanduser()
                if not reference.is_absolute():
                    if base is None:
                        raise ConfigError("Relative PromptSuite reference_audio requires prompt_suite_base_dir")
                    reference = base / reference
            case_steps = case.steps if case.steps is not None else self.eval.steps
            effective_search_budget = (
                self.eval.search_total_nfe_budget
                if self.eval.search_total_nfe_budget > 0 or self.eval.search_mode == "none"
                else case_steps * self.eval.candidate_count
            )
            checked_eval = replace(
                self.eval, prompt_suite=None, prompt_suite_base_dir=None,
                prompt_id=case.case_id, style_prompt=case.style_prompt, lyrics=case.lyrics,
                reference_audio=reference, seed=case.seed,
                duration_seconds=case.duration_seconds if case.duration_seconds is not None else self.eval.duration_seconds,
                steps=case_steps,
                cfg_strength=case.cfg_strength if case.cfg_strength is not None else self.eval.cfg_strength,
                candidate_count=1, seeds_per_prompt=1,
                search_mode=self.eval.search_mode,
                search_candidates=self.eval.search_candidates,
                search_total_nfe_budget=effective_search_budget,
                search_step_scale=self.eval.search_step_scale,
                search_proposal_mode=self.eval.search_proposal_mode,
                search_verifier_fallback=self.eval.search_verifier_fallback,
            )
            replace(self, eval=checked_eval).validate()

    def _validate_generate(self, *, deferred_audio_input: bool = False) -> None:
        backend = self.trainer.backend
        from arrietty.backend_facts import backend_attribute

        # Imported here, not at module scope: the backend package reaches
        # arrietty.config at import time, so a top-level import would cycle.
        from arrietty.model_backends.registry import all_backend_ids

        if backend not in all_backend_ids():
            raise ConfigError(
                "trainer.backend is not a registered training backend"
            )
        self._validate_eval_reference_audio_support(backend)
        from arrietty.generation_capabilities import generation_adapter_policy

        self._validate_generation_adapter_policy(generation_adapter_policy(backend))

        if self.trainer.checkpoints_dir is None:
            raise ConfigError("trainer.checkpoints_dir is required for run_mode=generate")
        if backend == "yue2":
            validate_yue2(self, training=False)
        if backend == "diffsinger":
            from arrietty.configs.diffsinger import validate_diffsinger_config

            validate_diffsinger_config(self)
        if backend == "folkrnn":
            validate_folkrnn_config(self)
        if backend == "ezaudio":
            from arrietty.configs.ezaudio import validate_ezaudio_config

            validate_ezaudio_config(self)
        if backend == "deepafx_st":
            validate_deepafx_st_config(self)
        if backend == "ultimate_drums":
            validate_ultimate_drums_config(self)
        if backend == "midigpt":
            from arrietty.configs.midigpt import validate_midigpt_config

            validate_midigpt_config(self)
        if backend == "tria":
            validate_tria_config(self)
        if backend == "mulacover":
            validate_mulacover_config(self)
        declared_validator = backend_attribute(backend, "CONFIG_VALIDATOR")
        if deferred_audio_input and backend in DEFERRED_AUDIO_INPUT_BACKENDS:
            declared_validator(self, deferred_audio_input=True)
        elif declared_validator is not None:
            declared_validator(self)
        self._validate_frozen_quantization(backend)
        self._validate_phase_offload(backend)
        self._validate_block_swap(backend)
        if not 1 <= self.eval.candidate_count <= 16:
            raise ConfigError("eval.candidate_count must be between 1 and 16")
        if not 1 <= self.eval.seeds_per_prompt <= 16:
            raise ConfigError("eval.seeds_per_prompt must be between 1 and 16")
        self._validate_inference_search()

    def _validate_inference_search(self) -> None:
        if self.eval.search_mode not in {"none", "sequential_best_of_n", "zero_order"}:
            raise ConfigError(f"Unsupported eval.search_mode: {self.eval.search_mode}")
        if self.eval.search_proposal_mode not in {"variance_preserving", "slerp", "antithetic"}:
            raise ConfigError(f"Unsupported eval.search_proposal_mode: {self.eval.search_proposal_mode}")
        if type(self.eval.search_candidates) is not int or not 1 <= self.eval.search_candidates <= 64:
            raise ConfigError("eval.search_candidates must be between 1 and 64")
        if type(self.eval.search_total_nfe_budget) is not int or self.eval.search_total_nfe_budget < 0:
            raise ConfigError("eval.search_total_nfe_budget must be >= 0")
        raw_scale = self.eval.search_step_scale
        if type(raw_scale) is bool or not isinstance(raw_scale, (int, float)):
            raise ConfigError("eval.search_step_scale must be in (0.0, 1.0]")
        try:
            scale_val = float(raw_scale)
        except OverflowError as exc:
            raise ConfigError("eval.search_step_scale must be in (0.0, 1.0]") from exc
        if not math.isfinite(scale_val) or not (0.0 < scale_val <= 1.0):
            raise ConfigError("eval.search_step_scale must be in (0.0, 1.0]")
        if type(self.eval.search_verifier_fallback) is not bool:
            raise ConfigError("eval.search_verifier_fallback must be a boolean")
        if self.eval.search_mode != "none":
            effective_budget = (
                self.eval.search_total_nfe_budget
                if self.eval.search_total_nfe_budget > 0
                else self.eval.steps * self.eval.candidate_count
            )
            if effective_budget < self.eval.search_candidates:
                raise ConfigError(
                    f"eval.search_total_nfe_budget ({effective_budget}) must be >= "
                    f"eval.search_candidates ({self.eval.search_candidates})"
                )

    def _validate_generation_adapter_policy(self, adapter_policy: str) -> None:
        """Validate only the adapter/base choice; backend input checks follow it."""
        backend = self.trainer.backend

        yue2_base = backend == "yue2" and self.yue2.generation_mode == "base"
        yue2_branch_adapter = backend == "yue2" and (
            self.eval.ar_adapter_path is not None or self.eval.nar_adapter_path is not None
        )
        adapter_missing = self.eval.adapter_path is None and not yue2_branch_adapter
        from arrietty.configs.music_policies import AR_BACKENDS, FLOW_BACKENDS, DIFFUSION_BACKENDS, VENDOR_BRIDGES

        if (backend in VOCAL_BACKENDS | AR_BACKENDS | FLOW_BACKENDS | DIFFUSION_BACKENDS | VENDOR_BRIDGES and self.multilora_stack
                and self.multilora_stack.multilora_slots):
            adapter_missing = False
        if adapter_missing and adapter_policy == "required":
            raise ConfigError("eval.adapter_path is required for run_mode=generate")
        if adapter_missing and adapter_policy == "branch-specific" and not yue2_base:
            raise ConfigError("eval.adapter_path is required for run_mode=generate")
        if yue2_base and (
            self.eval.adapter_path is not None
            or self.eval.ar_adapter_path is not None
            or self.eval.nar_adapter_path is not None
        ):
            raise ConfigError("YuE2 base generation must not set eval.adapter_path or branch adapter paths")

    def _validate_train(self) -> None:
        from arrietty.configs.music_policies import (
            AR_BACKENDS, DIFFUSION_BACKENDS, FLOW_BACKENDS, VENDOR_BRIDGES, preference_training,
        )

        backend = self.trainer.backend
        self.lora.validate_loraplus(backend, caption_engine=self.music_captioning.engine)
        flow = FLOW_BACKENDS | DIFFUSION_BACKENDS
        if backend not in flow | {"acemusic_flash"} and (self.lora.dop_enabled or self.lora.anchor_alpha):
            raise ConfigError(f"{backend} does not support dop_enabled or anchor_alpha")
        if backend in VENDOR_BRIDGES and self.lora.ema_mode != "none":
            raise ConfigError(f"{backend} does not support native adapter EMA")
        if (self.preference_rl and self.preference_rl.preference_rl_enabled
                and backend not in AR_BACKENDS | flow | VENDOR_BRIDGES | {"acemusic_flash"}):
            raise ConfigError(f"{backend} does not support preference_rl")
        if self.preference_rl is not None and (
            self.preference_rl.preference_rl_enabled or self.preference_rl.iterative_dpo_enabled
        ):
            from arrietty.configs.reward_validation import validate_iterative_dpo_policy_pair

            validate_iterative_dpo_policy_pair(self.preference_rl, self.reward_scorer)
            if (
                self.preference_rl.iterative_dpo_enabled
                and self.preference_rl.iterative_dpo_rounds > 1
                and backend != "acemusic_flash"
            ):
                raise ConfigError(
                    f"{backend} offline preference trainer supports iterative_dpo_rounds=1; "
                    "multi-round online rollouts require acemusic_flash or IterativeDpoEngine.run_round"
                )
        if backend == "tango2" and self.audio_diffusion.objective == "dpo" and preference_training(self):
            raise ConfigError("Tango2 legacy dpo conflicts with shared preference training")
        if (backend in VOCAL_BACKENDS and self.multilora_stack and self.multilora_stack.multilora_export_path
                and len(self.multilora_stack.multilora_slots) > 15):
            raise ConfigError("Vocal export reserves one slot for the trained voice, leaving at most 15 slots")
        if backend == "songbloom" and self.dataset.manifest_csv is None:
            raise ConfigError("SongBloom requires dataset.manifest_csv")

        if (self.trainer.backend not in DATASET_OPTIONAL_BACKENDS and self.dataset.manifest_csv is None
                and self.dataset.dataset_json is None and self.dataset.yue_jsonl is None and not preference_training(self)
                and not (self.trainer.backend == "acemusic_flash" and self.acemusic_flash.dataset_prep_enabled
                         and self.acemusic_flash.dataset_prep_input_dir is not None)
                and not (self.trainer.backend == "acemusic_flash" and self.acemusic_flash.preference_rl_enabled
                         and (self.acemusic_flash.preference_dataset_path or self.acemusic_flash.reviews_dir))):
            raise ConfigError("dataset.manifest_csv, dataset.dataset_json, or dataset.yue_jsonl is required")
        if self.dataset.tag_position not in {"prepend", "append", "replace"}:
            raise ConfigError("dataset.tag_position must be prepend, append, or replace")
        if not 0 <= self.dataset.genre_ratio <= 100:
            raise ConfigError("dataset.genre_ratio must be between 0 and 100")
        allowed_preprocess = {
            "dataset_operation_plan",
            "dataset_profile",
            "dataset_validator",
            "dataset_filter",
            "group_split",
            "duplicate_audit",
            "batch_segment_planner",
            "captioner",
            "loudness_transform",
            "audio_resample",
            "silence_trim",
            "preprocess_materialize",
        }
        invalid_preprocess = [
            str(step.get("type", ""))
            for step in self.dataset.preprocess_steps
            if str(step.get("type", "")) not in allowed_preprocess
        ]
        if invalid_preprocess:
            raise ConfigError("dataset.preprocess_steps contains unsupported nodes: " + ", ".join(invalid_preprocess))
        if self.dataset.preprocess_steps and self.dataset.manifest_csv is None:
            raise ConfigError("dataset preprocessing nodes require dataset.manifest_csv")

        backend = self.trainer.backend
        # Imported here, not at module scope: the backend package reaches
        # arrietty.config at import time, so a top-level import would cycle.
        from arrietty.model_backends.registry import all_backend_ids

        if backend not in all_backend_ids():
            raise ConfigError(
                "trainer.backend is not a registered training backend"
            )
        self._validate_eval_reference_audio_support(backend)
        # A backend-local CONFIG_VALIDATOR takes precedence. The explicit chain
        # supplies validation for backends without that declaration.
        # Note: introducing a genuinely new typed config dataclass on RunConfig
        # still requires adding its field here; shared families resolve via
        # BackendManifest.config_spec.section.
        from arrietty.backend_facts import backend_attribute

        section = config_section_for_backend(backend)
        declared_validator = backend_attribute(backend, "CONFIG_VALIDATOR")
        if declared_validator is not None:
            declared_validator(self)
        elif backend == "acestep":
            self._validate_acestep()
        elif backend == "songbloom":
            self._validate_songbloom()
        elif backend == "yue":
            self._validate_yue()
        elif backend == "yue2":
            validate_yue2(self, training=True)
        elif backend == "funmusic":
            self._validate_funmusic()
        elif backend == "muse":
            self._validate_muse()
        elif backend == "musicgen":
            self._validate_musicgen()
        elif backend == "songgen":
            self._validate_songgen()
        elif backend == "openmusic":
            validate_openmusic_config(self)
        elif backend == "mustango":
            validate_mustango_config(self)
        elif backend == "fluxmusic":
            validate_fluxmusic_config(self)
        elif section == "audio_diffusion":
            validate_audio_diffusion_config(self)
        elif section == "audiocraft":
            validate_audiocraft_config(self)
        elif backend == "diffrhythm":
            validate_diffrhythm_config(self)
        elif backend == "stable_audio_open":
            validate_stable_audio_open_config(self)
        elif section == "musecontrol":
            validate_musecontrol_config(self)
        elif backend == "versband":
            validate_versband_config(self)
        elif backend == "notagen":
            validate_notagen_config(self)
        elif backend == "musicldm":
            validate_musicldm_config(self)
        elif backend == "heartlib":
            self._validate_heartlib()
        elif backend == "mulacover":
            validate_mulacover_config(self)
        elif backend == "minimax_music3":
            self._validate_minimax_music3()
        elif backend == "acemusic_flash":
            validate_acemusic_flash_config(self)

        validate_generation_backend(self)
        validate_resume_support(self)
        if self.lora.attention_type not in {"self", "cross", "both"}:
            raise ConfigError("lora.attention_type must be self, cross, or both")
        if self.trainer.log_level not in {"debug", "info", "warning"}:
            raise ConfigError("trainer.log_level must be debug, info, or warning")
        if not self.trainer.sample_subdir.strip():
            raise ConfigError("trainer.sample_subdir must not be empty")
        self._validate_frozen_quantization(backend)
        self._validate_phase_offload(backend)
        capabilities = optimization_capabilities(backend)
        self._validate_block_swap(backend)
        if self.trainer.precompute_vae_latents and not capabilities.precompute_vae_latents and self.trainer.precompute_fail_if_unsupported:
            raise ConfigError(f"{backend} does not implement VAE / codec latent precompute")
        if self.trainer.precompute_conditioning_embeddings and not capabilities.precompute_conditioning_embeddings and self.trainer.precompute_fail_if_unsupported:
            raise ConfigError(f"{backend} does not implement conditioning embedding precompute")
        if self.trainer.offload_encoder and not capabilities.offload_encoder and self.trainer.offload_encoder_fail_if_unsupported:
            raise ConfigError(f"{backend} does not implement encoder offload")

    def _validate_phase_offload(self, backend: str) -> None:
        if self.trainer.phase_offload_mode not in {"none", "cpu"}:
            raise ConfigError("trainer.phase_offload_mode must be none or cpu")
        if (self.trainer.phase_offload_mode != "none"
                and not supports_phase_cpu_offload(backend, self.run_mode)
                and self.trainer.phase_offload_fail_if_unsupported):
            raise ConfigError(
                f"{backend} does not implement phase CPU offload for {self.run_mode} runs"
            )

    def _validate_eval_reference_audio_support(self, backend: str) -> None:
        reference_audio = self.eval.reference_audio
        if reference_audio is None:
            return
        from arrietty.inference_capabilities import supports_reference_audio

        if supports_reference_audio(backend):
            return
        raise ConfigError(f"{backend} does not support eval.reference_audio")

    def _validate_frozen_quantization(self, backend: str) -> None:
        mode = self.trainer.quantization_mode
        if mode not in {"none", "int8", "nf4", "convrot8", "fp8_scaled"}:
            raise ConfigError("trainer.quantization_mode must be none, int8, nf4, convrot8, or fp8_scaled")
        if mode != "none" and not self.trainer.quantize_frozen_only:
            raise ConfigError(f"trainer.quantization_mode={mode} requires quantize_frozen_only=true")
        if not supports_frozen_quantization(backend, mode, self.run_mode) and self.trainer.quantization_fail_if_unsupported:
            raise ConfigError(f"{backend} does not implement frozen-weight {mode} quantization for {self.run_mode} runs")

    def _validate_block_swap(self, backend: str) -> None:
        if self.trainer.block_swap_count < 0:
            raise ConfigError("trainer.block_swap_count must not be negative")
        if self.trainer.block_swap_resident_blocks < -1:
            raise ConfigError("trainer.block_swap_resident_blocks must be -1 or greater")
        if not 0.0 <= self.trainer.block_swap_resident_fraction <= 1.0:
            raise ConfigError("trainer.block_swap_resident_fraction must be between 0 and 1")
        if int(getattr(self.trainer, "block_swap_ring_size", 2)) < 0:
            raise ConfigError("trainer.block_swap_ring_size must not be negative")
        from arrietty.block_swap_config import block_swap_requested
        if (block_swap_requested(self)
                and not supports_transformer_block_swap(backend, self.run_mode)
                and self.trainer.block_swap_fail_if_unsupported):
            raise ConfigError(
                f"{backend} does not implement transformer block swapping for {self.run_mode} runs"
            )

    def _validate_acestep(self) -> None:
        if self.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for acestep backend")
        if self.trainer.model_variant not in VARIANT_REPOS:
            raise ConfigError(f"trainer.model_variant must be one of {'/'.join(VARIANT_REPOS)}")
        if self.acestep.num_inference_steps <= 0:
            raise ConfigError("acestep.num_inference_steps must be positive")
        if self.acestep.prefetch_factor < 0:
            raise ConfigError("acestep.prefetch_factor must be non-negative")

    def _validate_songbloom(self) -> None:
        if self.trainer.model_variant not in {"songbloom_full_150s", "songbloom_full_150s_dpo", "songbloom_full_240s"}:
            raise ConfigError("trainer.model_variant must be one of songbloom_full_150s/songbloom_full_150s_dpo/songbloom_full_240s")
        if self.songbloom.sketch_method not in {"latent_hash"}:
            raise ConfigError("songbloom.sketch_method must be latent_hash")
        if self.songbloom.lyric_processor not in {"checkpoint_default", "raw", "pinyin", "phoneme"}:
            raise ConfigError("songbloom.lyric_processor must be checkpoint_default, raw, pinyin, or phoneme")
        if not 0.0 <= self.songbloom.cfg_dropout <= 1.0:
            raise ConfigError("songbloom.cfg_dropout must be between 0 and 1")
        if not 0.0 <= self.songbloom.h_dropout <= 1.0:
            raise ConfigError("songbloom.h_dropout must be between 0 and 1")
        if self.songbloom.timestep_sampler not in {"uniform", "logit_normal", "trunc_logit_normal"}:
            raise ConfigError("songbloom.timestep_sampler must be uniform, logit_normal, or trunc_logit_normal")
        if not 0.0 <= self.songbloom.lyrics_dropout <= 1.0:
            raise ConfigError("songbloom.lyrics_dropout must be between 0 and 1")
        if not 0.0 <= self.songbloom.prompt_wav_dropout <= 1.0:
            raise ConfigError("songbloom.prompt_wav_dropout must be between 0 and 1")

    def _validate_yue(self) -> None:
        if self.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for yue backend")
        if self.trainer.model_variant not in {"en_cot", "en_icl", "jp_kr_cot", "jp_kr_icl", "zh_cot", "zh_icl", "yue_base", "yue_large"}:
            raise ConfigError(
                "trainer.model_variant must be one of en_cot/en_icl/jp_kr_cot/jp_kr_icl/zh_cot/zh_icl "
                "(legacy yue_base/yue_large are also accepted)"
            )
        from arrietty.configs.music_policies import preference_training
        if self.dataset.manifest_csv is None and self.dataset.yue_jsonl is None and not preference_training(self):
            raise ConfigError("YuE requires dataset.manifest_csv with YuE artifact columns or dataset.yue_jsonl.")
        if self.yue.tokenizer_model is None:
            raise ConfigError("yue.tokenizer_model is required for yue backend")
        if self.trainer.optimizer_type == "prodigy":
            raise ConfigError("trainer.optimizer_type=prodigy is not supported by the YuE trainer bridge yet")
        if self.yue.preprocess_mode not in {"cot", "icl_cot"}:
            raise ConfigError("yue.preprocess_mode must be cot or icl_cot")
        if self.trainer.model_variant.endswith("_icl") and self.yue.preprocess_mode != "icl_cot":
            raise ConfigError("YuE ICL variants require yue.preprocess_mode=icl_cot")
        if self.yue.preprocess_mode == "icl_cot" and self.yue.audio_prompt_modes != ["mixture"]:
            raise ConfigError("YuE native ICL training supports yue.audio_prompt_modes=[mixture]")
        if self.yue.preprocess_mode == "icl_cot" and self.trainer.sample_every_n_epochs > 0:
            validate_yue_reference(self.yue)
        if self.yue.order not in {"textfirst", "audiofirst"}:
            raise ConfigError("yue.order must be textfirst or audiofirst")
        if not self.yue.audio_prompt_modes:
            raise ConfigError("yue.audio_prompt_modes must not be empty")
        allowed_audio_prompt_modes = {"dual", "inst", "vocal", "mixture"}
        invalid_modes = [mode for mode in self.yue.audio_prompt_modes if mode not in allowed_audio_prompt_modes]
        if invalid_modes:
            raise ConfigError("yue.audio_prompt_modes contains unsupported values: " + ", ".join(invalid_modes))
        split_values = [part.strip() for part in self.yue.data_split.split(",") if part.strip()]
        if len(split_values) != 3 or any(not value.isdigit() for value in split_values):
            raise ConfigError("yue.data_split must be a comma-separated train,valid,test triple like 900,50,50")
        if self.yue.sequence_length <= 1:
            raise ConfigError("yue.sequence_length must be greater than 1")
        if self.yue.train_iters <= 0:
            raise ConfigError("yue.train_iters must be positive")
        if self.yue.workers <= 0:
            raise ConfigError("yue.workers must be positive")
        if self.yue.partitions <= 0:
            raise ConfigError("yue.partitions must be positive")
        if not 0.0 <= self.yue.instruction_dropout_rate <= 1.0:
            raise ConfigError("yue.instruction_dropout_rate must be between 0 and 1")
        if self.yue.audio_prompt_len <= 0:
            raise ConfigError("yue.audio_prompt_len must be positive")

    def _validate_funmusic(self) -> None:
        if self.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for funmusic backend")
        if self.trainer.model_variant not in {
            "InspireMusic-Base", "InspireMusic-Base-24kHz", "InspireMusic-1.5B",
            "InspireMusic-1.5B-24kHz", "InspireMusic-1.5B-Long",
        }:
            raise ConfigError(
                "trainer.model_variant must be a published InspireMusic Base, Base-24kHz, "
                "1.5B, 1.5B-24kHz, or 1.5B-Long checkpoint"
            )
        if self.dataset.manifest_csv is None:
            raise ConfigError("FunMusic requires dataset.manifest_csv with prepacked parquet paths")
        if self.funmusic.train_engine not in {"torch_ddp", "deepspeed"}:
            raise ConfigError("funmusic.train_engine must be torch_ddp or deepspeed")
        if self.funmusic.num_processes <= 0 or self.funmusic.prefetch <= 0:
            raise ConfigError("funmusic.num_processes and funmusic.prefetch must be positive")
        if self.trainer.num_workers <= 0:
            raise ConfigError("trainer.num_workers must be positive for funmusic prefetching")

    def _validate_muse(self) -> None:
        if self.trainer.model_variant != "Muse-0.6b":
            raise ConfigError("trainer.model_variant must be Muse-0.6b (the upstream LoRA base is published for this size)")
        if self.muse.train_jsonl is None and self.dataset.dataset_json is None:
            raise ConfigError("Muse requires muse.train_jsonl or dataset.dataset_json with messages JSONL")
        if self.muse.num_processes <= 0 or self.muse.dataset_num_proc <= 0:
            raise ConfigError("muse.num_processes and muse.dataset_num_proc must be positive")
        if self.muse.max_length <= 0 or self.muse.max_new_tokens <= 0 or self.muse.decoder_steps <= 0:
            raise ConfigError("Muse sequence and decoder limits must be positive")

    def _validate_musicgen(self) -> None:
        variants = {"musicgen-small", "musicgen-medium", "musicgen-large", "musicgen-melody", "musicgen-melody-large", "musicgen-stereo-small"}
        if self.trainer.model_variant not in variants:
            raise ConfigError("trainer.model_variant must be a supported MusicGen or MusicGen Melody checkpoint")
        from arrietty.configs.music_policies import preference_training
        if self.dataset.manifest_csv is None and not preference_training(self):
            raise ConfigError("MusicGen requires dataset.manifest_csv")
        if self.dataset.max_duration > 30:
            raise ConfigError("MusicGen training clips must be at most 30 seconds")
        if self.musicgen.duration_seconds <= 0 or self.musicgen.top_k <= 0 or self.musicgen.temperature <= 0:
            raise ConfigError("MusicGen generation controls must be positive")

    def _validate_songgen(self) -> None:
        if self.trainer.model_variant not in {"mixed_pro", "interleaving_A_V"}:
            raise ConfigError("trainer.model_variant must be mixed_pro or interleaving_A_V for SongGen")
        if (
            self.trainer.model_variant == "interleaving_A_V"
            and self.songgen.vocal_audio_column == self.songgen.accompaniment_audio_column
        ):
            raise ConfigError("SongGen dual-track vocal and accompaniment columns must be distinct")
        if self.trainer.vendor_repo is None:
            raise ConfigError("trainer.vendor_repo is required for SongGen")
        if self.dataset.manifest_csv is None:
            raise ConfigError("SongGen requires dataset.manifest_csv")
        if self.dataset.max_duration > 30:
            raise ConfigError("SongGen training clips must be at most 30 seconds")
        if self.songgen.duration_seconds <= 0 or self.songgen.max_new_tokens <= 0 or self.songgen.guidance_scale <= 0:
            raise ConfigError("SongGen generation controls must be positive")
        if self.songgen.guidance_scale != 1.0:
            raise ConfigError("SongGen guidance_scale must be 1.0; upstream SongGen does not implement classifier-free guidance")

    def _validate_heartlib(self) -> None:
        if self.heartlib.token_source not in {"exact", "official_encoder", "bridge_experimental"}:
            raise ConfigError("heartlib.token_source must be exact, official_encoder, or bridge_experimental")
        if self.heartlib.token_source == "exact" and not self.heartlib.token_column.strip():
            raise ConfigError("HeartMuLa exact-token mode requires heartlib.token_column")
        probability = self.heartlib.scheduled_sampling_max_probability
        if not 0 <= probability <= 1:
            raise ConfigError("HeartMuLa scheduled sampling probability must be between 0 and 1")
        if self.heartlib.scheduled_sampling_start_epoch < 1:
            raise ConfigError("HeartMuLa scheduled sampling start epoch must be positive")

    def _validate_minimax_music3(self) -> None:
        if self.trainer.model_variant != "music3":
            raise ConfigError("trainer.model_variant must be music3 for minimax_music3")
        if self.dataset.manifest_csv is None:
            raise ConfigError("MiniMax Music 3 requires dataset.manifest_csv")
        components = self.minimax_music3.training_components
        if components not in {"renderer", "autoregressive", "joint"}:
            raise ConfigError("MiniMax Music 3 training_components must be renderer, autoregressive, or joint")
        from arrietty.assets.minimax_music3 import resolved_minimax_music3_assets

        resolved_minimax_music3_assets(self)
        if self.dataset.max_duration > 30:
            raise ConfigError("MiniMax Music 3 training clips must be at most 30 seconds")
        if self.minimax_music3.duration_seconds <= 0 or self.minimax_music3.inference_steps <= 0:
            raise ConfigError("MiniMax Music 3 generation controls must be positive")
        if components in {"autoregressive", "joint"} and not self.minimax_music3.rvq_tokens_column.strip():
            raise ConfigError("MiniMax Music 3 AR training requires rvq_tokens_column")
        if self.minimax_music3.ar_learning_rate <= 0:
            raise ConfigError("MiniMax Music 3 ar_learning_rate must be positive")

    def to_dict(self) -> dict[str, Any]:
        return run_config_to_dict(self)
