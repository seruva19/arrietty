# YingMusic-Singer-Plus — vendored source

Upstream: https://github.com/ASLP-lab/YingMusic-Singer-Plus at `baa409c2e7e5e775f09b4e92a220808f4827d2cc`.
Weights: https://huggingface.co/ASLP-lab/YingMusic-Singer-Plus at `9b3f444f2bccd77fbc03e32eb7c334fc96040b8d`, pinned file
by file in `src/arrietty/assets/yingmusic_singer.py`; the lyric front end's `poly_bert_model.onnx` comes from the authors'
Space at `92715003f208d5c05d625c1736ff03125a014ee8`. Paper: arXiv 2603.24589.

## Terms

The README: "The code and model weights in this project are licensed under CC BY 4.0, **except** for the following: The
VAE model weights and inference code (in `src/YingMusic-Singer/utils/stable-audio-tools`) are derived from Stable Audio
Open by Stability AI, and are licensed under the Stability AI Community License." Both texts are kept: `LICENSE`
(CC BY 4.0) and `LICENSE-STABILITY`. The Hugging Face model card says `license: cc-by-4.0`.

So in this backend:

* CC BY 4.0: the DiT, the melody extractor weights, and every vendored file outside
  `src/YingMusicSinger/utils/stable_audio_tools/`. Attribution: Chunbo Hao, Junjie Zheng, Guobin Ma, Yuepeng Jiang,
  Huakang Chen, Wenjie Tian, Gongyu Chen, Zihao Chen, Lei Xie (ASLP@NPU and GiantNetwork AI Lab).
* Stability AI Community License: `src/YingMusicSinger/utils/stable_audio_tools/` and the VAE weights, which Arrietty
  keeps in their own file (`vae.safetensors`). Research and non-commercial use is free; commercial use requires
  registering with Stability AI and ends above USD 1M annual revenue; distribution must carry the licence, a notice file
  with "This Stability AI Model is licensed under the Stability AI Community License, Copyright © Stability AI Ltd. All
  Rights Reserved", and "Powered by Stability AI"; outputs may not be used to create or improve a foundational generative
  model. A LoRA over the DiT does not modify the VAE, but every generation decodes through it.
* The g2p front end under `utils/f5_tts/g2p/` is Amphion's (MIT, per-file headers) and `utils/f5_tts/thirdparty/LangSegment`
  is LangSegment (MIT). It phonemizes through `phonemizer` and the espeak-ng system library (both GPL-3.0), called as
  installed dependencies as DiffRhythm's front end calls them; none of their code is vendored.
* The melody extractor is the encoder of openvpi's SOME (MIT code).

## What is here

The 59 upstream files the model, its VAE, the melody extractor and the lyric front end import or open, unmodified. The
14.8 MB `chinese_lexicon.txt` is byte-identical to the copy upstream's Space and DiffRhythm's front end ship.

| File | sha256 |
| --- | --- |
| `LICENSE` | `943b146ced10ef29c50c75f9fd83f8e7e53680e15a28b509d766df2815cb2126` |
| `LICENSE-STABILITY` | `245a9b611c6465504418b53d111b881dc08d18c1710499870ec7c030b8f18230` |
| `requirements.txt` | `ebe57d884cbdd8c083a41c2624517d1ae02920f2a3d12c2d3dbdaf1d5eca1793` |
| `src/YingMusicSinger/config/YingMusic_Singer.yaml` | `e378b3b0891e82b0b03a2e183adca292c7c17e7fbd9bec9acfe426a3596f567d` |
| `src/YingMusicSinger/config/stable_audio_2_0_vae_20hz_official.json` | `6c70de797bae6a3362ed7f2afb91d19ce5c979cdd2dbfa4ae000b9bdef02acbc` |
| `src/YingMusicSinger/infer/YingMusicSinger.py` | `4d215f6c5c92495894a8c1ee3ce15f595eda0f75d202fcc27270042cea13d00e` |
| `src/YingMusicSinger/melody/Gconform.py` | `a398c89e77dbb1760e7de2a73b0bc6592f8877dd26552b01113c6e47b854bf54` |
| `src/YingMusicSinger/melody/Gconv.py` | `3e5b46037b69473abbfd0ccc8ad41695ec686c2233b7c868cf7ee6cc310539f2` |
| `src/YingMusicSinger/melody/SmoothMelody.py` | `e4f2f23da8cb8dc128aa75d663991fab7a044688ee175c1216b4428d7e0a27b1` |
| `src/YingMusicSinger/melody/midi_extractor.py` | `b5a7a8663ba9a9a8eda5fad9ca201622063deaea25415d0ee69b8e32f89fadd5` |
| `src/YingMusicSinger/models/__init__.py` | `cddb4461a231b4b51634466a26af44825d30cb62fab09be0b4fa77e9739b3088` |
| `src/YingMusicSinger/models/dit.py` | `9d5364223139ff517ce4734ab8c8540021497883be93217edec13a731958ee8d` |
| `src/YingMusicSinger/models/model.py` | `a2e6f811955fe8795123f8f98a738f28c84717149275485e6753eeaf43dd49de` |
| `src/YingMusicSinger/models/modules.py` | `f947da510fc2d490ee95614c9b98926ecf737270f674ccece10158cefc91fcb6` |
| `src/YingMusicSinger/utils/cnen_tokenizer.py` | `3ea3c0d3a00d72640cc84ae3e2d5cb8b1acefffba0ae5984f21beb7ad019fede` |
| `src/YingMusicSinger/utils/common.py` | `ea03c7364c0c013ff649367a3bfda8658735ca0ee1b55fa01b62e2305e459e4e` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/__init__.py` | `00b82962c1dccb8a5a1e7a7a052f84a09ef00de2494c5a0937a0ee3c51a805b9` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/chinese_model_g2p.py` | `dfb4c8dc170b315f7ce644bd24f2aef60d1f88532823c1e4f558dfd3a1dbd562` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/cleaners.py` | `f687eaddfa3dc0ecdf654eda36151ce9c4fe5cdd5788724f29fb2cf9aed0697d` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/english.py` | `b235d0c3e74404ba35b40afbe3ee2457e2a125251c1dc296992841983932e052` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/french.py` | `95a66c530b499874878c543a493e30dfa37263e02559512ed2f02ce806b054e7` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/german.py` | `03039ced7f896d3bc452944e4056c093335ddd1a97c28a44ee3c3238ce5a2c3a` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/korean.py` | `d827b6ae1c63aab9952046c281ffc64590eb849f6a70f4a9f9c92703fdd6a9b0` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/mandarin.py` | `05e7d68a127e8eb9ad37d96a4b77244821d93c5ea261b61ae8dec839c12d97da` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/text_tokenizers.py` | `c4f01bd5eaab8bc63ee9876439908130f2324c2be10b2eb7e57ae68cd3f4db59` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p/vocab.json` | `0f5c44e05f79df8ae4fd77d7772950436a8bacc83d134fdf0ae3c72412b5676a` |
| `src/YingMusicSinger/utils/f5_tts/g2p/g2p_generation.py` | `8444db20f5e74aec5db87163207c8eda1b9e5d732bf923a9ecdaee335df1bc7e` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/bpmf_2_pinyin.txt` | `bf24a3306ffbef6b1fbfc1780e25933361bc4d6587b8eb331b13241b8d892ba2` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/chinese_lexicon.txt` | `a3a7685d1c3e68eb2fa304bfc63e90c90c3c1a1948839a5b1b507b2131b3e2fb` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/config.json` | `5a16b71fe399bfa6114053a1e249665c0d7921a6a1c10b3f530cb7d213f8a735` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/polychar.txt` | `9df819e371415c23e26a2907236a0228ef93772cc698d93dc0c18844956d1011` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/polydict.json` | `ec6c8bd6d223205f48a17a07720bc594c20b3eab5460175414f7ebee1e66b6b9` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/polydict_r.json` | `386e90aecf0f9bdbeac41541d7013e347594188962e17c7daee83caf40d993d2` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/g2p_chinese_model/vocab.txt` | `45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c` |
| `src/YingMusicSinger/utils/f5_tts/g2p/sources/pinyin_2_bpmf.txt` | `dc8b048a20cf61d04b5a36bc6939db74095719b8099269a1269023ee3e6535b4` |
| `src/YingMusicSinger/utils/f5_tts/g2p/utils/front_utils.py` | `dbeb715f5580cb6d7ec9899e619e618d5ea54cedda06c3d2e5af501342574202` |
| `src/YingMusicSinger/utils/f5_tts/g2p/utils/g2p.py` | `d80ba0fde88ae3e3fff16c4b64bd2999fbe3dcdb38eff56c6062e6dd9c261ac8` |
| `src/YingMusicSinger/utils/f5_tts/g2p/utils/log.py` | `914c78cf9501c4c9bb0bab5b82eee82eab7c0dd330f10126fe7872b3125c5134` |
| `src/YingMusicSinger/utils/f5_tts/g2p/utils/mls_en.json` | `ad7511cf9b27f6d43caf531198413f060b08c12249fc179d7be3aa5cae1c3530` |
| `src/YingMusicSinger/utils/f5_tts/thirdparty/LangSegment/LangSegment.py` | `78668a4a3356ed3354095f3f8becba416ce57ced439de9311eea9e95bf5bb972` |
| `src/YingMusicSinger/utils/f5_tts/thirdparty/LangSegment/__init__.py` | `15cb00f4942c967865e2e7d68ce4f8dd659a0465b8e9db967e45392414914152` |
| `src/YingMusicSinger/utils/f5_tts/thirdparty/LangSegment/utils/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/YingMusicSinger/utils/f5_tts/thirdparty/LangSegment/utils/num.py` | `f0761e22530fb1a7ca204749844ca1b2f64a0d2f2b2b22a2d28167854e54b54f` |
| `src/YingMusicSinger/utils/lrc_align.py` | `00da7d93868e7ec7443b84fd1a46bcd43dd9eab470b94f1f8cf28c1d1c5022e3` |
| `src/YingMusicSinger/utils/mel_spectrogram.py` | `f47791b3100c2bf906930a6f5bcdaf58bbd52eb84a3c0b81ab1e95ca5186e346` |
| `src/YingMusicSinger/utils/smooth_ending.py` | `1e8926db7b1b75bec3de05ff266ce68d2b6f40c16d3fa1fc58a6c0caf14f10d0` |
| `src/YingMusicSinger/utils/stable_audio_tools/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/YingMusicSinger/utils/stable_audio_tools/adp.py` | `5cacca9dee915f7402c274d76153127cd3eb2c6d582440c7f90276fb92c4b61a` |
| `src/YingMusicSinger/utils/stable_audio_tools/autoencoders.py` | `584094afd641cfbcd900f118947c10b9a5ba95f6cc083457deb9d730cb00a827` |
| `src/YingMusicSinger/utils/stable_audio_tools/blocks.py` | `2c8d4aef32434aae4bce3139ebf3de602f8f4a28bb174a62b6c82d32aa6c26f4` |
| `src/YingMusicSinger/utils/stable_audio_tools/bottleneck.py` | `be15cc2b0749100879ece745e8c90862ac7bbbdd4a4e36b05253c076c02ad18b` |
| `src/YingMusicSinger/utils/stable_audio_tools/conditioners.py` | `e5096288b3ba196bef36e41a6ad8273ef5fbf10b91b3aacbd2abeeeee659a229` |
| `src/YingMusicSinger/utils/stable_audio_tools/diffusion.py` | `79aadfbcb6ffb323143db5f7e916700ec6a4bf7256ec894d8db7a4be532e1a7c` |
| `src/YingMusicSinger/utils/stable_audio_tools/dit.py` | `4a789933b5590f77000989279599080c8bceec0b654262ee3a87b6ce700fac86` |
| `src/YingMusicSinger/utils/stable_audio_tools/factory.py` | `ad0762a5ebe7b569bce627ac50cb7c496bbab22d2649640f76d8ca8e1f4c3593` |
| `src/YingMusicSinger/utils/stable_audio_tools/pretransforms.py` | `d28d01420855f0515619b236b261797a8735131e0d2e31ca0e9058b53faa0226` |
| `src/YingMusicSinger/utils/stable_audio_tools/transformer.py` | `64726c115113e0df38b7effd344ca37bc9b1dad32d153b26318306e847406ccf` |
| `src/YingMusicSinger/utils/stable_audio_tools/utils.py` | `5b7f8dca79df1afce802b8466ba4c7e6d074d088077bc7509ebc990e208a7b58` |
| `src/YingMusicSinger/utils/stable_audio_tools/vae_copysyn.py` | `4d4e67660b4a6501eb9174d2e25b4044657d80fa59b2e2c9c54d29e54a08281a` |

## Integration requirements

The release exposes inference but no training entry point. Arrietty retains the published
sampling path and restates the F5-TTS objective using the constructor's masking and dropout
parameters plus the paper's CKA term. Modules import through `src.YingMusicSinger`; the runtime
isolates those package names, redirects the lyric front end's relative resources to pinned
assets, and preserves the model's disabled attention-mask setting.

## Not vendored

`src/third_party/` (the Mel-band RoFormer separator and its training code), `app*.py`, `infer_api.py`, `inference_mp*`,
`initialization.py`, `Dockerfile`, `assets/`, `examples/`, `utils/checkpoint.py` (imports a `singer` package that does
not exist), `utils/f5_tts/g2p/infer_dpo.py`, `utils/stable_audio_tools/bottleneck copy.py`, and `poly_bert_model.onnx`
(fetched with the checkpoints). Arrietty restates the dataset, the objective and training around these files; inference
is upstream's `YingMusicSinger.forward`.

## Arrietty modifications

The stable-audio VAE demo output directory uses a repository-relative default.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `src/YingMusicSinger/utils/stable_audio_tools/factory.py`.
