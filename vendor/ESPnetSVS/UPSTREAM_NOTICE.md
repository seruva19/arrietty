# ESPnet-Muskits SVS - vendored source

Upstream: https://github.com/espnet/espnet at tag `v.202511`, commit `2d139b9198f954b55444c6b359d814164bc70817`
(Apache-2.0, `LICENSE`), except `espnet2/gan_svs/vits/generator.py` and `espnet2/gan_svs/vits/vits.py`, which are taken
at commit `b08bffad2a9970b2004800ab2eb16c2d813980d7` ("fix visinger2 inference 1) support phoneme duration as input",
2025-11-21). For those two files the diff from the tag to that commit is exactly that commit's own diff: at the tag,
`VISingerGenerator.inference` always predicts phone durations and ignores the given ones.
Weights: https://huggingface.co/espnet/aceopencpop_svs_visinger2_40singer_pretrain at
`8620f8f72df95d1d60dc3d7483f4da9acf8073be`, pinned file by file in `src/arrietty/assets/espnet_svs.py`.

## Terms

* Code: ESPnet, Apache-2.0. The files originate as raw git blobs (LF), with the documented local prose changes below. Before those changes, 97 were byte-identical
  to the copies in the `espnet==202511` wheel; the two files above come from the later commit; `LICENSE` is not in the wheel.
* Weights: CC BY 4.0 per the model card (`500epoch.pth`, 448,208,603 bytes, sha256
  `4125552c2bbd45e21137dd016bf00e3c1f3ca335eb027e0fef49967c388ee171`).
* Training data: ACE-Opencpop (`espnet/ace-opencpop-segments`), CC BY-NC 4.0; the backend is non-commercial.
* The full `espnet` package is not a dependency; Arrietty uses the retained source subset.

## What is here

The import closure of `ESPnetGANSVSModel`, `VITS` (VISinger 2 generator and discriminator), `LogMelFbank`, `Dio`,
`GlobalMVN` and `SyllableScoreFeats`: 100 files. Not vendored: `SVSPreprocessor` (its score/label block is restated in
`training/espnet_svs_data.py`), `SingingGenerate` and the task/trainer classes (restated in `training/espnet_svs.py`).
`espnet2/gan_tts/wavenet/` also holds `WaveNet.py`, which nothing imports and which collides with `wavenet.py` on
case-insensitive filesystems; it is left out.

| File | sha256 |
| --- | --- |
| `espnet/__init__.py` | `6bdae3fc535604c26c2ac3ce39c04a187c51700fc3412e88242d5cfaa92fdd57` |
| `espnet/nets/__init__.py` | `aba1b9ff25a1b69d8a6905e7ed877205b5b8af6f3d1d9e82bb28b8aaed9aaeee` |
| `espnet/nets/pytorch_backend/__init__.py` | `aba1b9ff25a1b69d8a6905e7ed877205b5b8af6f3d1d9e82bb28b8aaed9aaeee` |
| `espnet/nets/pytorch_backend/conformer/__init__.py` | `aba1b9ff25a1b69d8a6905e7ed877205b5b8af6f3d1d9e82bb28b8aaed9aaeee` |
| `espnet/nets/pytorch_backend/conformer/convolution.py` | `c0e143379063b25193d5995f78525ddf890a419b324a2fe3e0d98642588d2fb1` |
| `espnet/nets/pytorch_backend/conformer/encoder.py` | `7a4ee718cd1e87714d8635ff37e2b5f6b8f7029ab154d3e4c809aa615d0579fc` |
| `espnet/nets/pytorch_backend/conformer/encoder_layer.py` | `8f64446904b3588f274eaa2ba60fb9305c2fba048c657d0b8338d85281907426` |
| `espnet/nets/pytorch_backend/conformer/swish.py` | `c0c67deeb12ad7a16e59f5d1a71c3dc1546ac52e5299d45d448f217064a9903e` |
| `espnet/nets/pytorch_backend/nets_utils.py` | `06bc561162c5b94ef00683c956852ae83b8a84750f28a91a88949e8efe53813a` |
| `espnet/nets/pytorch_backend/transducer/__init__.py` | `aba1b9ff25a1b69d8a6905e7ed877205b5b8af6f3d1d9e82bb28b8aaed9aaeee` |
| `espnet/nets/pytorch_backend/transducer/vgg2l.py` | `bf6080f7f73c29ac63c7e6332b86c003ac3dcb564d79c3d2529d0adbd4f854a2` |
| `espnet/nets/pytorch_backend/transformer/__init__.py` | `aba1b9ff25a1b69d8a6905e7ed877205b5b8af6f3d1d9e82bb28b8aaed9aaeee` |
| `espnet/nets/pytorch_backend/transformer/attention.py` | `f0aa4d5d37e3062de3559a4cbe63696f2ba297481e9a8c079565688a83da7305` |
| `espnet/nets/pytorch_backend/transformer/embedding.py` | `c36a7c4e62548fb1ff28a61024e9cab26a448b196c447f807fc353677e0d3c92` |
| `espnet/nets/pytorch_backend/transformer/layer_norm.py` | `5f2b40be03a3f345a6d86231ba38e3acf1f22eb28ec81d17474d908cb06ad8fd` |
| `espnet/nets/pytorch_backend/transformer/multi_layer_conv.py` | `2f76c22351da891b55af475864f359ce83c3344d35be81c19010cac368533e9d` |
| `espnet/nets/pytorch_backend/transformer/positionwise_feed_forward.py` | `b9980b46e2c2bec968c20bfa99a494996e156d53db95dbbb7005c0a2fc76eef0` |
| `espnet/nets/pytorch_backend/transformer/repeat.py` | `9fefa31e135c0f8c4da1ac9437be162075210bf5f23fcd1b702d256e584783ad` |
| `espnet/nets/pytorch_backend/transformer/subsampling.py` | `28b95d91d39eee14e6ba23334d46ac3c5ddda33f9f624a06275bb3c1d70c8f13` |
| `espnet2/__init__.py` | `a4208d6844c46508a0d15a453b9e8277f01cc68e715343bd07179fcba7a83cf2` |
| `espnet2/asr/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/asr/frontend/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/asr/frontend/abs_frontend.py` | `8138a597ba5d3b31182c84bd5285ceeb0089460b2c653e5ccb59e9e4ba029e89` |
| `espnet2/asr/frontend/cnn.py` | `7e3728e9d1550f9acee8dfb39547fb0ff19b21fc07eaa003dd1cd3f0928935f4` |
| `espnet2/enh/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/enh/layers/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/enh/layers/complex_utils.py` | `0cb8bb4b91f5b362303f0007a416574f19b88bd9162cecb72a37dcb599f53e59` |
| `espnet2/gan_svs/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/gan_svs/abs_gan_svs.py` | `708792f519057cf815239c26d28b2c1ed1f7cdc969cbeec8bf7cd038d57417a3` |
| `espnet2/gan_svs/avocodo/__init__.py` | `dd079e4e177dfe22faf95c0828c5e747981b68cf79997250d52a96290a5da01e` |
| `espnet2/gan_svs/avocodo/avocodo.py` | `c78d70a6a59b77ad279030907895c470262b260037d5c042cf5bff91aa8ac2ab` |
| `espnet2/gan_svs/espnet_model.py` | `297b101c43f5feca9c52ff7446be329c5f5c23ae9b5cc7b9735a6a70c867b624` |
| `espnet2/gan_svs/uhifigan/__init__.py` | `6af32c5f28f51e6660c33d75af49247628e70f33b29cca74d6fe6e165dd4a50a` |
| `espnet2/gan_svs/uhifigan/sine_generator.py` | `f2211657deab1698564af4f3cdc49ce02c4e61f2fdddf090dbc1977ec2e5fc3b` |
| `espnet2/gan_svs/uhifigan/uhifigan.py` | `efbc84fc3a973a7f48d931350d74a25d7f344139457bf94a293adb79aad5cf94` |
| `espnet2/gan_svs/utils/__init__.py` | `1f903073b927630196f11ca4501836bc3a90a5e6745a0192b79ace7b8f2d2576` |
| `espnet2/gan_svs/utils/expand_f0.py` | `2da20ff54f8a8e7fe89a1f794e4c55be9947acd4dfa8781af8d61573a17454cc` |
| `espnet2/gan_svs/visinger2/__init__.py` | `6a1fd055b99bb84bc567d075f715001ef2c894825e61db8731bc4dc1af25f453` |
| `espnet2/gan_svs/visinger2/ddsp.py` | `8fe04eadcd6f05bb172de461a42059e563d6e7897d3c8a48a2f2b4b8f6fb626d` |
| `espnet2/gan_svs/visinger2/visinger2_vocoder.py` | `983a777ad73b428a0563f8d9c8051ea3e7d9b9c219f8cbb4a87badcea8dc7d7b` |
| `espnet2/gan_svs/vits/__init__.py` | `300e2c9c6f498bb5eee2db6df07b955aeab25e682e05bc8b357a6aecaa6e58d7` |
| `espnet2/gan_svs/vits/duration_predictor.py` | `60169972095851b60c219bfa5fb219a37253773a6663c3a3a1760ba27f5b64a3` |
| `espnet2/gan_svs/vits/generator.py` | `62b3bcd8e96148e39543e40e8da4a64d787b4b48c8cab9af95e78063f086f91b` |
| `espnet2/gan_svs/vits/length_regulator.py` | `161c70c8d5befcbb5ad48fa5f792770e347f19224607bb7e3ab3d20eaa8cc7be` |
| `espnet2/gan_svs/vits/phoneme_predictor.py` | `7b5f6a1ba7fad3848650d5eebd7a9fc8f4b69db34cd419034c260f09b11d6377` |
| `espnet2/gan_svs/vits/pitch_predictor.py` | `5bcfac87542bf1b176a3b572f1382ad8df85a3664bbb2f8b55e2fd373aca762e` |
| `espnet2/gan_svs/vits/prior_decoder.py` | `453e16252902201778bb1089634273dd734d54e899d29b9b0597bc3206a9a61b` |
| `espnet2/gan_svs/vits/text_encoder.py` | `3363b81f1c80ee6a795943e098f0b901c7f7abd046bb785467cf48018990b16a` |
| `espnet2/gan_svs/vits/vits.py` | `12ebbeb05484fa9a15fc2aa7fd4cf348547ab5cda9816ab60665f658137a9e64` |
| `espnet2/gan_tts/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/gan_tts/abs_gan_tts.py` | `4cc5f98a70ac6052c2f11499b088f25a6b63f21036dd2566a28c542c41d7fe09` |
| `espnet2/gan_tts/hifigan/__init__.py` | `8c8ebdc7b384da1e6a79d0e5186e9c97cd2d9ba2772b63fc2dd3807f4937d63e` |
| `espnet2/gan_tts/hifigan/hifigan.py` | `9aafcca3d2760439550313c095b3befb88f1f589e0885f0d67a1e2eddf19fcc1` |
| `espnet2/gan_tts/hifigan/loss.py` | `a3fe20d347641f7bae7467ce3e922137d794751557c11c57d9b11a4387cdeec4` |
| `espnet2/gan_tts/hifigan/residual_block.py` | `831a3118b1941e55e8a17e7b69d0383231f51e9db65da0dbdd555546b9cecd89` |
| `espnet2/gan_tts/melgan/__init__.py` | `69a182282499932cfd280468fd8646410ba4e6e42120ec5755c56b712406e3b3` |
| `espnet2/gan_tts/melgan/melgan.py` | `240eb6d49a849d996c517da0bc69632dd82dc3307a57ca1a131e1c052888b5e4` |
| `espnet2/gan_tts/melgan/pqmf.py` | `12ecd8a7ef61744a3b6947d36c8d162db8e3a2e63b9576d2b71e3aaf5af0abb6` |
| `espnet2/gan_tts/melgan/residual_stack.py` | `5e7974d315b929bf7097d9921cea7f76fefe07c6c40afa050f711283bfd66fa5` |
| `espnet2/gan_tts/utils/__init__.py` | `b9f5c64e16dae4da6fdb92a009d889fac90122bbb8406e323d27a99da946f8de` |
| `espnet2/gan_tts/utils/get_random_segments.py` | `080d09b95d1b6e48aa7e8dd197ffe3dab34ec970a43bcf86d54abc3d92c13e3b` |
| `espnet2/gan_tts/vits/__init__.py` | `120df85eea0a00fe0e5a01648fd51d0bcb076ebc7e10de834b46778344640ad1` |
| `espnet2/gan_tts/vits/duration_predictor.py` | `233c23ae849c0ed96611bc81c4605e55a1466b78b224c22db77b08b8575aeb9e` |
| `espnet2/gan_tts/vits/flow.py` | `45832a4532c010a94663021252ea505e7faa900268a75b747df69a418469840e` |
| `espnet2/gan_tts/vits/generator.py` | `75ff088d43103f76550d42ce13d38139408733159ccfe208a23183c1025c245b` |
| `espnet2/gan_tts/vits/loss.py` | `7eecbe7d8924c91820f73d00c452f17d267d21e234458cd37955534dd55f66a9` |
| `espnet2/gan_tts/vits/monotonic_align/__init__.py` | `464c603d2b075aacf3ab6ad778cda25a3cc40bf0cac244bacc0c010d1c95201d` |
| `espnet2/gan_tts/vits/posterior_encoder.py` | `f78e79da40124d9c51a135c67f37c221c5a8f6f4d557ae2d61d408b2f30241a8` |
| `espnet2/gan_tts/vits/residual_coupling.py` | `4033970961e6ca5d59825c6bd50e45b487630c44a95f42737f5dc66e8dc76dc8` |
| `espnet2/gan_tts/vits/text_encoder.py` | `3169be593580956d009fa22bae0412e05df34b06d3bde1cee2121c9f422a24ca` |
| `espnet2/gan_tts/vits/transform.py` | `a27c1a7eef5017ef833703ac768788cf96470be162e01e8bcd998f4d6425687a` |
| `espnet2/gan_tts/vits/vits.py` | `45aadf9dc6711d05cd83d4f670e327a9c938d08eaca1532a6970f6a02e2faec8` |
| `espnet2/gan_tts/wavenet/__init__.py` | `19adc30abc1ab9d3e896620a292e0f5d3945d1f114124d7a970580f347dbf6b2` |
| `espnet2/gan_tts/wavenet/residual_block.py` | `e7b2e08ce83a24f0cfe5f98cc63e8203cabde20b143fd7f9c764915e3b23c266` |
| `espnet2/gan_tts/wavenet/wavenet.py` | `1745bb70a36fc6e4e50a7b79e1909e698b6bee6b7c7d7839106b7c9b40b8f8bf` |
| `espnet2/layers/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/layers/abs_normalize.py` | `ceecc1a7a9d9da863edec2f102048f92b31d9fccf4dd3ac5f979a0b8096e9ff8` |
| `espnet2/layers/global_mvn.py` | `79bcc4dbce8885bf3289aeebf2266cff4f3b8b05a623c0fa578a155982dbc2c2` |
| `espnet2/layers/inversible_interface.py` | `05765130dfc44f2da032b8ba60bd9269d310d2e60fb41163a2dbf8b0d1d2ed79` |
| `espnet2/layers/log_mel.py` | `6bb193bc09aaef22a91b1a2bde8e8f8859cf561792d7aa84623601270fe0ad63` |
| `espnet2/layers/stft.py` | `232acacbb4fe0e9a2d40da62b46885343962de1cba8a010b6eea7ab2a725e43a` |
| `espnet2/svs/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/svs/abs_svs.py` | `52d21bca8b5028bad51ae2b1b95a8c1d0453c42c0c2503377148e2bcaae9944d` |
| `espnet2/svs/feats_extract/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/svs/feats_extract/score_feats_extract.py` | `ee03e60a1df9e9195bf8798c14109623460166a13e60e0f9b8c126f660fc75f4` |
| `espnet2/torch_utils/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/torch_utils/device_funcs.py` | `4edecbb2a5e61683873d9c35f18ee15fbc78a5c99af09f8d31940d59b7c40108` |
| `espnet2/train/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/train/abs_espnet_model.py` | `d4dd94de195a5a05430c9398d196e2eea88c6848e4b8e783a1d41876ebe377ad` |
| `espnet2/train/abs_gan_espnet_model.py` | `7b63fee4cd3e5d9cc5734eebcc7b5965b43025d1e75694b1866e1eaa56f9561a` |
| `espnet2/tts/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/tts/abs_tts.py` | `a6a71e8dd4c31462a08157b7fde8ea96cbcd6e89cbfb067c35fe9ce9dda58c49` |
| `espnet2/tts/feats_extract/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/tts/feats_extract/abs_feats_extract.py` | `550091facc81851015d8c0843e9faf2a0004ebbadf01671498e64ee77b54adfa` |
| `espnet2/tts/feats_extract/dio.py` | `c01b613282f0bf82830057265f3616e3fc6bb93e3be27c2b96efaae6b4b51dff` |
| `espnet2/tts/feats_extract/log_mel_fbank.py` | `bae6dd838fe36ec305a514dc183a8ba2bbcc13bd30f560ac4bf3af5d861ae343` |
| `espnet2/utils/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `espnet2/utils/types.py` | `66b73b97296cd8810b717d78db8038592071c1f0d80d793fe1676c178f8db6bc` |
| `LICENSE` | `4696c3c9551da6fef1368be1e4ed2c80cf13e55448c6dcf2aba9462f5ff29ef5` |
| `espnet/version.txt` | `665a9f4aa429c8419d2a6b871f1a62ba182041dc38a02b37c94102bd33a22a9a` |

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `espnet2/gan_svs/vits/vits.py`.

## Original upstream identities of locally modified files

These immutable upstream SHA-256 identities are distinct from the current redistributed-byte pins above.

- `espnet2/gan_svs/vits/vits.py`: `c253b8cefa0c24789ff48530db0b896f2b6b305f06d9e2fc269e9f7a46f49ab9`
