"""Declarative checkpoint repositories, variants, and required asset names."""

CORE_REPO = "ACE-Step/Ace-Step1.5"
CORE_REVISION = "19671f406d603126926c1b7e2adc169acbcade22"
# The handler initialises its LM even when CoT is disabled and requires the
# turbo snapshot as a shared runtime asset. Provision both from the same pinned
# core revision so inference never falls back to mutable ``main`` downloads.
CORE_PATTERNS = [
    "vae/*",
    "Qwen3-Embedding-0.6B/*",
    "acestep-5Hz-lm-1.7B/*",
    "acestep-v15-turbo/*",
]
VARIANT_REPOS = {
    "turbo": "ACE-Step/acestep-v15-turbo", "base": "ACE-Step/acestep-v15-base",
    "sft": "ACE-Step/acestep-v15-sft", "xl_turbo": "ACE-Step/acestep-v15-xl-turbo",
    "xl_base": "ACE-Step/acestep-v15-xl-base", "xl_sft": "ACE-Step/acestep-v15-xl-sft",
    "turbo_shift1": "ACE-Music/acestep-v15-turbo-shift1",
    "turbo_shift3": "ACE-Music/acestep-v15-turbo-shift3",
    "turbo_continuous": "ACE-Music/acestep-v15-turbo-continuous",
}
VARIANT_REVISIONS = {
    "turbo_shift1": "5b86586cc1faecd5214281b05440c8903b6da20f",
    "turbo_shift3": "625a282f7c8d882c930a5e500be4c82800f84fb4",
    "turbo_continuous": "f8e893768347fd42f5988e07d1d80675fc3e5718",
    "turbo": "c410d249e71ea9385a7b586865e65b1473e1098d",
    "base": "e432212fec32b8965a14ffa57ae653438d6abd14",
    "sft": "c410d249e71ea9385a7b586865e65b1473e1098d",
    "xl_turbo": "d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee",
    "xl_base": "220c1166efbdd9583eafcb12eb160594bbfcb241",
    "xl_sft": "d06de46b4622f781cf07f4a013a67d591ca52819",
}
SONGBLOOM_MIRROR_REPO = "rsxdalv/SongBloom"
SONGBLOOM_VARIANT_REPOS = {
    "songbloom_full_150s": SONGBLOOM_MIRROR_REPO,
    "songbloom_full_150s_dpo": SONGBLOOM_MIRROR_REPO,
}
SONGBLOOM_MANUAL_VARIANTS = frozenset({"songbloom_full_240s"})
SONGBLOOM_MIRROR_REVISION = "093351709a0efa263569cc4b679429d38f4508ec"
MUSE_BASE_REPOS = {"Muse-0.6b": "bolshyC/Muse-0.6b"}
FUNMUSIC_REPOS = {
    "InspireMusic-Base": "FunAudioLLM/InspireMusic-Base",
    "InspireMusic-Base-24kHz": "FunAudioLLM/InspireMusic-Base-24kHz",
    "InspireMusic-1.5B": "FunAudioLLM/InspireMusic-1.5B",
    "InspireMusic-1.5B-24kHz": "FunAudioLLM/InspireMusic-1.5B-24kHz",
    "InspireMusic-1.5B-Long": "FunAudioLLM/InspireMusic-1.5B-Long",
}
FUNMUSIC_MODELSCOPE_REPOS = {
    **{variant: f"iic/{variant}" for variant in FUNMUSIC_REPOS},
    "InspireMusic-Base": "iic/InspireMusic",
}
YUE_VARIANT_REPOS = {
    "en_cot": "m-a-p/YuE-s1-7B-anneal-en-cot", "en_icl": "m-a-p/YuE-s1-7B-anneal-en-icl",
    "jp_kr_cot": "m-a-p/YuE-s1-7B-anneal-jp-kr-cot", "jp_kr_icl": "m-a-p/YuE-s1-7B-anneal-jp-kr-icl",
    "zh_cot": "m-a-p/YuE-s1-7B-anneal-zh-cot", "zh_icl": "m-a-p/YuE-s1-7B-anneal-zh-icl",
    "yue_base": "m-a-p/YuE-s1-7B-anneal-en-cot", "yue_large": "m-a-p/YuE-s1-7B-anneal-en-cot",
}
SONGGENERATION_VARIANT_DIRS = {
    name: name for name in (
        "songgeneration_base", "songgeneration_base_new", "songgeneration_base_full",
        "songgeneration_large", "songgeneration_v2_large",
    )
}
DIFFRHYTHM2_VARIANT_DIRS = {"diffrhythm2": "diffrhythm2"}
DIFFRHYTHM2_REPO = "ASLP-lab/DiffRhythm2"
# Pin the released weight bundle rather than following the mutable default branch.
DIFFRHYTHM2_REVISION = "9aa15742e4889c0eb2e198db6fdab1facf1b6761"
DIFFRHYTHM2_MULAN_REVISION = "2e01c796b71dca71b45251384c04cd7b237c9020"
DIFFRHYTHM2_FILES = ("model.safetensors", "config.json", "decoder.bin", "decoder.json")
DIFFRHYTHM2_FILE_PINS = {
    "model.safetensors": (4_545_024_856, "a3745f77199eef0615e3ec21288663f9c6b3234078b62c9be8ad040061fc921e"),
    "config.json": (262, "606d6392fdd00398d36373574b4990199580ec7dcc0bd82903a1ff00de82c249"),
    "decoder.bin": (523_071_584, "9ec403c3e8b9ef59f4adbb6d4e4a930f2a1c2d88ff488329fed74e04f15d1cfb"),
    "decoder.json": (544, "3d96454939a75879b2a8911826ab7371f91e7245d01de858250e92c90520a3b5"),
}
SONGGENERATION_VARIANT_REPOS = {
    "songgeneration_base": "lglg666/SongGeneration-base",
    "songgeneration_base_new": "lglg666/SongGeneration-base-new",
    "songgeneration_base_full": "lglg666/SongGeneration-base-full",
    "songgeneration_large": "lglg666/SongGeneration-large",
    "songgeneration_v2_large": "lglg666/SongGeneration-v2-large",
}
SONGGENERATION_VARIANT_REVISIONS = {
    "songgeneration_base": "0730c1874831a6e7aca481be1fd9852c46be46cd",
    "songgeneration_base_new": "6f5da44b2ec38c5599d475d16cbe89c1af858284",
    "songgeneration_base_full": "19ebdb6090e4df5c1e211ffb9588f9c8d98c9279",
    "songgeneration_large": "75e20435b1cc7f97339f453c84ae5cffba58f5ea",
    "songgeneration_v2_large": "115805364ad74479fb3764fe65970c92faeb1a5a",
}
SONGGENERATION_RUNTIME_REPO = "lglg666/SongGeneration-Runtime"
SONGGENERATION_RUNTIME_DIR = "songgeneration_runtime"
HEARTLIB_VARIANT_DIRS = {"heartmula_3b": "heartmula_3b", "heartmula_rl_3b": "heartmula_rl_3b"}
HEARTLIB_MODEL_REPOS = {
    "heartmula_3b": "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",
    "heartmula_rl_3b": "HeartMuLa/HeartMuLa-RL-oss-3B-20260123",
}
HEARTLIB_MODEL_DIRS = {
    "heartmula_3b": "HeartMuLa-oss-3B-happy-new-year",
    "heartmula_rl_3b": "HeartMuLa-RL-oss-3B-20260123",
}
HEARTLIB_GENERATION_REPO = "HeartMuLa/HeartMuLaGen"
HEARTLIB_CODEC_REPO = "HeartMuLa/HeartCodec-oss-20260123"
HEARTLIB_CODEC_DIR = "HeartCodec-oss"
SHAO_VARIANT_DIRS = {"shao_v1": "shao"}
SHAO_REPO = "liujiafeng/Shao-MusicGeneration-v1.0"
SHAO_BACKBONE_PATTERNS = ["backbone/**", "dac_rvq_2490000.ckpt", "*.json", "*.txt", "README.md"]
SHAO_SUPERRES_PATTERNS = ["superresolution/**"]
MUSICGEN_REPOS = {
    "musicgen-small": "facebook/musicgen-small", "musicgen-medium": "facebook/musicgen-medium",
    "musicgen-large": "facebook/musicgen-large", "musicgen-melody": "facebook/musicgen-melody",
    "musicgen-melody-large": "facebook/musicgen-melody-large",
    "musicgen-stereo-small": "facebook/musicgen-stereo-small",
}
MUSICGEN_REVISIONS = {
    "musicgen-small": "4c8334b02c6ec4e8664a91979669a501ec497792",
    "musicgen-medium": "d3bd7b00761b78ad7a8a05145ee31e7832e9916c",
    "musicgen-large": "15ccdc92099879e47b6da12c350cdb71d4eab3ca",
    "musicgen-melody": "68d653a95788ec0d2b0abccab22c0b3a200c2d90",
    "musicgen-melody-large": "6fdf8d3d815995108c9bdb5183414ff464b171ac",
    "musicgen-stereo-small": "3a110c0092820d470372c880c5ea06ce21a78ddd",
}
MUSICGEN_STEREO_SMALL_REVISION = "3a110c0092820d470372c880c5ea06ce21a78ddd"
MUSICGEN_STEREO_SMALL_SHA256 = "0130758fdb8e4fda25f813b5f2301da70b197fef8ce7d92b6e8b97489ec745de"
MUSICGEN_STEREO_SMALL_SIZE = 1215815916
MUSICGEN_STEREO_SMALL_FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "preprocessor_config.json", "special_tokens_map.json", "spiece.model",
    "tokenizer.json", "tokenizer_config.json",
)
SONGGEN_REPOS = {
    "mixed_pro": "LiuZH-19/SongGen_mixed_pro",
    "interleaving_A_V": "LiuZH-19/SongGen_interleaving_A_V",
}
SONGGEN_XCODEC_REPO = "ZhenYe234/xcodec"
SONGGEN_XCODEC_FILE = "xcodec_hubert_general_audio_v2.pth"
SONGGEN_HUBERT_REPO = "ZhenYe234/hubert_base_general_audio"
SONGGEN_MERT_REPO = "m-a-p/MERT-v1-330M"
SONGGEN_MERT_REVISION = "5240c2708a5acaee1007f43fb9735c7dcd0b78c9"
OPENMUSIC_REPO = "lichang0928/QA-MDT"
OPENMUSIC_REVISION = "4d8c2c18aae4bffb491923e46dcdca09c9c0c404"
OPENMUSIC_CHECKPOINT = "checkpoint_389999.ckpt"
OPENMUSIC_FLAN_REPO = "google/flan-t5-large"
OPENMUSIC_CLAP_REPO = "lukewys/laion_clap"
OPENMUSIC_CLAP_FILE = "music_speech_audioset_epoch_15_esc_89.98.pt"
OPENMUSIC_ROBERTA_REPO = "FacebookAI/roberta-base"
MINIMAX_MUSIC3_COMFY_REPO = "Comfy-Org/MiniMax-Music-3"
MINIMAX_MUSIC3_OFFICIAL_REPO = "MiniMaxAI/MiniMax-Music3"
MINIMAX_MUSIC3_FILES = (
    "diffusion_models/minimax_music3_dit_fp16.safetensors", "vae/minimax_music3_dav.safetensors",
)
ACEMUSIC_FLASH_VARIANTS = {"acemusic_flash_bf16", "acemusic_flash_fp8", "acemusic_flash_int8", "acemusic_flash_int4"}
ACEMUSIC_FLASH_REPO = "ACE-Music/ACE-Music-V1-Flash"
ACEMUSIC_FLASH_REVISION = "24af681c6be59f85cca8213a898de2e0b854ea04"
STABLE_AUDIO3_VARIANTS = {"small-music-base", "small-sfx-base", "medium-base"}
SONGBLOOM_SHARED_FILES = ["stable_audio_1920_vae.json", "autoencoder_music_dsp1920.ckpt", "vocab_g2p.yaml"]
AUTO_DOWNLOAD_UNSUPPORTED_BACKENDS: frozenset[str] = frozenset({
    "magenta_rt",
    "folkrnn", "mulacover", "musegran",
    "acestep_captioner", "moss_music", "mufun",
    "music_flamingo", "audio_flamingo_3", "qwen3_omni_30b", "laion_music_whisper", "tempo_rl_music",
    "sonicverse", "futga", "blap", "lp_music_caps",
    "musilingo", "songprep", "songformer",
    "apollo", "audio_omni", "auffusion", "basic_pitch", "bs_roformer", "clamp3",
    "clearervoice", "controlfoley",
    "demucs", "deformer", "flashsr", "fluidsynth", "foleyworld", "groovamusic", "humaneness_sv", "hunyuanvideo_foley",
    "jam_0_5", "kimi_audio", "make_an_audio_2", "melodyflow", "mert_v2", "mimi", "mimo_audio", "mmaudio",
    "mmt", "moss_soundeffect_v2", "mt3", "muq", "muscriptor", "musicgen_stem", "omniaudio_360", "open_qwen_music", "openbeats1", "prismaudio", "qwen3_tts", "sam_audio", "scnet", "sheetsage2",
    "so_vits_svc", "soulx_singer", "stable_audio_open_small", "stage", "step_audio_editx", "text2midi", "thinksound",
    "vevo_1_5", "vocalrender", "voxcpm2", "xcodec2", "yourmt3_plus",
})
