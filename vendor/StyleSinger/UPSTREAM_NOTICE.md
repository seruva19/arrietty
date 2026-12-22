# StyleSinger — vendored source

Upstream code: https://github.com/AaronZ345/StyleSinger at `5a977c426b16bf683baa2686c2327c3fd09b88dc` (MIT in `LICENSE`).
Checkpoint repository: https://huggingface.co/AaronZ345/StyleSinger/tree/f56dda8b688a56d1925df1ba47207f54f85b6cdf (repository tagged MIT); pinned file by file in `src/arrietty/assets/stylesinger.py`. The checkpoint is Chinese-only.

## Terms

The upstream code is MIT-licensed. The checkpoint repository is tagged MIT, but its model card does not provide explicit
checkpoint-weight license terms; those rights remain unconfirmed. The upstream README requests that users obtain consent
before generating someone's singing: https://github.com/AaronZ345/StyleSinger/blob/5a977c426b16bf683baa2686c2327c3fd09b88dc/README.md.

## What is here

The 51 files the acoustic model, its NSF-HiFiGAN, the emotion encoder, the hyperparameter chain and the feature
code import, unmodified:

| File | sha256 |
| --- | --- |
| `data_gen/tts/emotion/audio.py` | `0177df23edab78371c55120bc86fabe60fb9f00e3da0690809cb2e7adbe26520` |
| `data_gen/tts/emotion/inference.py` | `353990ab1bec0b8063950df848825822d94ccb82e490f33eedb692c3e7b27f96` |
| `data_gen/tts/emotion/model.py` | `0a014b2f659c642a5dcb736a334ecaf7d47506cea5e297f03dce9a3a824986a2` |
| `data_gen/tts/emotion/params_data.py` | `e2f2298b8597aa91c4b84cad7b462a736aea8c94eab86f641f151128aa156b28` |
| `data_gen/tts/emotion/params_model.py` | `e062e61d1e22fee5b7b633ab64f368ad01df748123cddefb7c1170cf1668d010` |
| `egs/datasets/audio/emotion/base_text2mel.yaml` | `bf7e47cb58035f90fbc7355952efd68c3073c806111a8a36e3b510ee70670671` |
| `egs/egs_bases/config_base.yaml` | `f73d3db5d7d0d8427a3c31539e2c9c57dc73157af7f3dd3618e37004c847364e` |
| `egs/egs_bases/tts/base.yaml` | `943e9df3aa37e522769b72ba6d2c063716139344e123be6a67a640fe1db091e0` |
| `egs/egs_bases/tts/fs2.yaml` | `a9428ba42e3b0f594d07c30a97c211c916deac14c1bed4e392c38b6188f12a83` |
| `egs/stylesinger.yaml` | `7f42023196eaf33bdc67030ae0bf5365c758755e724ecf645f743da2211b6f1a` |
| `LICENSE` | `5f0c9f1adfe17e12017cf8a1ed0633e43b60163d51e9901993c081c8496f69ca` |
| `modules/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `modules/commons/common_layers.py` | `c424562645433a1bb2f134088c91426122421673231b5a0fd06897166464dc46` |
| `modules/commons/espnet_positional_embedding.py` | `24cc079afa4b269e5ec7b971ef44a7364a30f5f862a7aad40736a70390dc54dd` |
| `modules/commons/ssim.py` | `a152d025241c3e8ecb40c946a4f2484a976c4e02111663608a614289460bef1d` |
| `modules/diff/diffusion.py` | `e93333bc8352f8ccba58663c5cc389c87a19a8f9af451632eb5ba06df6e7a928` |
| `modules/diff/gaussian_multinomial_diffusion.py` | `dc3370e29f49c6dae3e8f8c52fe9a41be6c05eef4f82e3536623fbd0f39c166b` |
| `modules/diff/net.py` | `a5f4c774e677ed989878f9ee694a43f8839d20fcb1111280d20aeccff98d2372` |
| `modules/diff/prodiff.py` | `a8a454aa82dc64711001c3772145fea2255c85406c7eee6498d385e613031285` |
| `modules/diff/shallow_diffusion_tts.py` | `2c8ede748b2ee1c6b1d9745e50193aa44978f76998197a9a00c5d4e2bc258723` |
| `modules/fastspeech/fs2.py` | `8d0b7cb2d3ce215c24c48b623939d8a2fe96840cb9347a0f231c921593ce31a9` |
| `modules/fastspeech/tts_modules.py` | `79c86c2b06156c066b49d59cecd042bbaf0681e578c6b1416dc0bac6a602fee9` |
| `modules/hifigan/hifigan_nsf.py` | `7449430b94a405b083225afe32e57ef66322379450434f3dba93b2b25c2c688b` |
| `modules/parallel_wavegan/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `modules/parallel_wavegan/layers/__init__.py` | `991938ae275c0f961ac6b250feba29ace8858bca615a2d04656cdc15169c8652` |
| `modules/parallel_wavegan/layers/causal_conv.py` | `6a75bd46e43310914438f01f7f10c85919f1134d2395899dde80fbcbfa383154` |
| `modules/parallel_wavegan/layers/pqmf.py` | `7c20eb8d7c32e2a9a127f594d081ae6b28df4052e2970b8a37c8d77266fc7f52` |
| `modules/parallel_wavegan/layers/residual_block.py` | `7501266dfe9d77e5c46ee5cb52b4fcd8f81b2d121a6c56661f1d65f77793f915` |
| `modules/parallel_wavegan/layers/residual_stack.py` | `d8c9f559185dbadcb75ed8b3c895e442765f487ec8261268c4104afbd647ef2e` |
| `modules/parallel_wavegan/layers/upsample.py` | `f3b658c3996914cd819ec1acab9400892ba4c30412dd8456a5308a5b263818bf` |
| `modules/parallel_wavegan/models/__init__.py` | `bbca179a2c897f299c4c07e161cdaba92b5f65a9ae17a832d0fcdfdb009bb3e1` |
| `modules/parallel_wavegan/models/melgan.py` | `dd0c600c5ae2236b2b7d1d09b1b2008dee8838b76a8a6f2ac6e6ff6eeb5a4ca9` |
| `modules/parallel_wavegan/models/parallel_wavegan.py` | `dea803e448dc328804eb73b278e8de37594219aa811fb9b574b2f8f5e70fc706` |
| `modules/parallel_wavegan/models/source.py` | `baa84cc9d67b9a1c2449b2127522a44f2772e91d4b1a06446219ab3980f39892` |
| `modules/parallel_wavegan/utils/__init__.py` | `906cdd1f8647d0e04b2a94532c000d4ac4c86ceace9b5c4e83f2b1c1388c4afe` |
| `modules/parallel_wavegan/utils/utils.py` | `7d4d81235b58893373efd507eec75b06f9e6e247a703401b1fd023e866d057b9` |
| `modules/StyleSinger/lse.py` | `d4df06fd50d1bc83f22bead0b7538e754c021e437b8a0f68ffd17bc499b621fa` |
| `modules/StyleSinger/RQ.py` | `3b71fc3049760a74958c6b44b5d6b3be11767648d466ae8052b92975ce96a223` |
| `modules/StyleSinger/stylesinger.py` | `5b53831d4213bc6837004f300fbb76888960fc98e99a7d0ce411e8ea8e8279f7` |
| `modules/StyleSinger/umln.py` | `6626cae8bfc360516d431fc162446129a0fd42e2d6f468330866ad3adf4a6166` |
| `modules/StyleSinger/wavenet.py` | `dacfbdbd57d7a2447c55811e3e298f0bc5c290117bc72d3ca0aef0611598a6ff` |
| `utils/__init__.py` | `5ad2d933999549f7fa1a50f3aaf2817be1216ca975126716968a6df83b138a1a` |
| `utils/audios/__init__.py` | `0998e09a28e139b2ab1eb5b005c7ccae654ceec546c88a9a36960540f2524341` |
| `utils/audios/vad.py` | `fe1e0878b125bbc965a3c098edd6e26968b7cf15ca82ddeb3213592073a64f92` |
| `utils/ckpt_utils.py` | `5f3fed08773288d26976591d987b0ff59ce7de96c3598f9b76571bd9dcf782d8` |
| `utils/cwt.py` | `facecf379abb747092d751a07fe2ad2f69ab792ce5bec03dddb4d0b55dd45cfc` |
| `utils/hparams.py` | `622e569f6915544787d2645248cf83a3001f7152806e7277a25fdfa55ae9065b` |
| `utils/pitch_utils.py` | `94661ed9ea7cf42afe40005a940319be4eea906b34a1e66d850ef20a1dac0115` |
| `utils/text/text_encoder.py` | `c0b8d61a621248160479d918c43b9446042dd5169989c040c9846bb598ccfafc` |
| `utils/tts_utils.py` | `efc6af1174cd6fda01933828893e9e3e72cbbc80f982a21a8514a0cf2bf5f981` |
| `ZH_checkpoint_phone_set.json` | `9f50b0e95ca22455d1015e23e339ac3f7e938e3a51ba0d63b11e67c2b04e7515` |

## Integration requirements

The checkpoint uses upstream's 48 kHz speaker/emotion conditioning path. GPL `parselmouth` is
not used; harvest supplies pitch. Current SciPy exposes `kaiser` under
`scipy.signal.windows`, so the runtime restores the legacy import name. The optional `pycwt`
path is replaced with a stand-in because this checkpoint does not use that pitch type. Generic
upstream package names and relative config paths are isolated by the runtime loader.

## Not vendored

`tasks/` (the Lightning-style trainer, datasets and vocoder wrappers), `data_gen/` apart from the emotion encoder, the MFA
and text front-ends, `inference/`, `vocoders/`, and every unused module. Arrietty restates the dataset, the losses, training
and inference around these files.

## Arrietty modifications

None to these files.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `data_gen/tts/emotion/inference.py`.
