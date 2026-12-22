# NNSVS - upstream notice

Vendored from [nnsvs/nnsvs](https://github.com/nnsvs/nnsvs) at commit `4415519486422e01df875f2a8afd69aed76286dc`
(the tip of `master`, last pushed 2023-10-09), licence MIT (`LICENSE`, Copyright (c) 2020 Ryuichi Yamamoto). The code in
`nnsvs/diffsinger/` is adapted by upstream from DiffSinger and carries its own MIT licence (`nnsvs/diffsinger/LICENSE`,
Copyright (c) 2021 Jinglin Liu).

The files originate as pinned git blobs written without line-ending conversion, with
the prose changes and scalar cutoff compatibility fix documented below. Arrietty removed a nonfunctional comment from
`nnsvs/pitch.py`;
its upstream SHA-256 is `463a6e3f7c5b615c0f008fc6665505ee3b980c7d4e9cf02f05df15c99f1d4f3f`.
Current packaged SHA-256 values appear below. Left out: `nnsvs/bin/` (Hydra command-line recipes, not imported),
`nnsvs/pretrained/` (a downloader of two Dropbox voicebanks whose terms are not stated), and `nnsvs/_example_data/`
(MusicXML scores whose README restricts them to research and development). Nothing imported at runtime refers to them;
`nnsvs.svs` mentions them only in a docstring example.

One import is satisfied without vendoring: `nnsvs/data/data_source.py` imports `parallel_wavegan.bin.preprocess.logmelfilterbank`
at module scope for its mel front-end. WORLD features never call it; `arrietty.training.nnsvs_runtime` puts a stand-in
module that raises on use into `sys.modules` for that import only and removes it afterwards.

## Components and their terms

| Component | Where it comes from | Terms (read, not assumed) |
| --- | --- | --- |
| NNSVS code | vendored here | MIT |
| Base weights: time-lag, duration and acoustic models and their scalers | `Canon/nnsvs-wavehax-base` @ `664c78067f6a836439368680297708e13b04602c`, directory `nnsvs_premium_acoustic_base_v1/` | the publisher's own terms, quoted below: public distribution, commercial use and redistribution permitted |
| Question set `jp_etk_002.hed` | `oatsu-gh/ENUNU_Training_Kit` tag v2.0.0 = `4ad349c4220da7e22c415aaa35d45c48c34ea455`, `hed/jp_etk_002.hed` (15,937 bytes, sha256 `4032badd9b14337ae38e0cdb7cdbe6e974a3c0707a1f20b7f75967df6314b2d2`) | Modified BSD (HTS Working Group), per the kit's `hed/LICENSE.md`, which names `*.hed` as its target files. The kit's code is **GPL-2.0** (`LICENSE.txt`); none of it is used or vendored, only this data file is fetched at provisioning |
| Sinsy score front-end | `pysinsy==0.0.5` (PyPI, MIT), which compiles the bundled `r9y9/sinsy` sources | Sinsy: Modified BSD (`src/COPYING`, Nagoya Institute of Technology); its bundled hts_engine API: Modified BSD; the Japanese dictionary ships with pysinsy |
| Context features, label I/O | `nnmnkwii==0.1.3` | MIT |
| WORLD analysis and synthesis | `pyworld==0.3.5` (WORLD by M. Morise) | pyworld MIT; WORLD modified BSD |
| Mel-cepstrum utilities | `pysptk==1.0.1` | MIT (SPTK sources Modified BSD) |
| Optimizer | `schedulefree==1.4.1` (facebookresearch/schedule_free) | Apache-2.0 |
| Loudness utilities imported by `nnsvs.gen` | `pyloudnorm` | MIT |

Not used: the Wavehax vocoder of the same weights repository (it needs the `taroushirani/nnsvs` `wavehax-support`
branch; synthesis here is WORLD), the speaker-conditioned v2 base (its directory ships weights but no model definitions
or scalers), uSFGAN and HN-SiFiGAN (no released vocoder matches these features), and upstream's own pretrained registry
(`r9y9/yoko_latest` and a 2022 model on Dropbox, terms not stated).

### The base weights' terms, verbatim

From `THIRD_PARTY_LICENSES.md` (sha256 `a5b23ffecd08516544bd903aa35785c67f81ac2ad53a7b304f092a1aa06e6ad0`) at the pinned revision:

> ## 学習データについて
>
> 本リポジトリのベースモデルは、以下の歌声データベースを用いて学習されています。
> 各データベースの権利者から利用許諾を得ています。
>
> | データベース | 提供・権利者 |
> |---|---|
> | 波音リツ | **カノン** |
> | 雨星サイファ | **ちかの** |
> | 花撫シア | **いつり** |
> | 黒昴宿 | **ATSUYA** |
> | おふとんP | **おふとんP** |
>
> **上記5名の権利者から、以下すべてについて許諾を得ています。**
>
> ---
>
> ## ベースモデルの利用条件
>
> | 項目 | 可否 |
> |---|---|
> | **公開配布** | ✅ 可 |
> | **商用利用**（fine-tune した成果物の商用利用を含む） | ✅ 可 |
> | **再配布**（ベース本体・派生モデルとも） | ✅ 可 |
> | **クレジット表記** | **任意**（義務ではありませんが、記載していただけると嬉しいです） |
> | その他の制限 | なし |
>
> > なお、上記はこのベースモデル（重み）に対する条件です。
> > **各歌声データベース自体を利用する場合は、それぞれの配布元の規約に従ってください。**

Translation:

> **About the training data.** The base models in this repository were trained on the following singing voice databases.
> Permission for use has been obtained from the rights holder of each database: Namine Ritsu (Canon), Amaboshi Cipher
> (Chikano), Hanade Shia (Itsuri), Kurosubaru Yado (ATSUYA), Ofuton P (Ofuton P). **Permission for all of the following
> has been obtained from these five rights holders.**
>
> **Terms of use of the base models.** Public distribution: permitted. Commercial use (including commercial use of what
> is produced by fine-tuning): permitted. Redistribution (of the base itself and of derived models): permitted. Credit:
> optional (not an obligation, but it would be appreciated). Other restrictions: none.
>
> Note that the above are the conditions for this base model (the weights). **When using a singing voice database
> itself, follow the terms of its distributor.**

The model card (`README.md`, sha256 `a1135d5efa5f246b7ca2302136c58648f939ddcc552040a23938271e1c158615`) repeats the four
points - 公開配布：可 / 商用利用：可（fine-tune した成果物の商用利用を含む） / 再配布：可（ベース本体・派生モデルとも） /
クレジット表記：任意 - and states that the base was trained 権利者から許諾を得ています (with the rights holders' permission).
Its Hugging Face licence tag is `other` (`base-model-terms`). Both files are copied beside the provisioned weights.
The suggested credit, from the same file: 「このモデルは以下の歌声データベースを学習に使用したベースモデルから作成されています:
波音リツ (カノン) / 雨星サイファ (ちかの) / 花撫シア (いつり) / 黒昴宿 (ATSUYA) / おふとんP (おふとんP)」 ("This model was made from a
base model trained on the following singing voice databases: ...").

Reading of the terms: they cover the weights and models derived from them, commercial use included; nothing restricts
fine-tuning. They grant nothing about the five databases' recordings, which Arrietty never downloads. The statement of
permission is the publisher's; the individual permissions are not published.



## Vendored files (sha256)

| file | bytes | sha256 |
| --- | --- | --- |
| `LICENSE` | 1,072 | `d0eb21735841293ea0244c9ef2f986646d383f1c4026726437f7875829428e6f` |
| `nnsvs/__init__.py` | 98 | `a204674e4e6cc4ca9078cdae5e15a8fc94847b3d02c6829cd8325556f25105d8` |
| `nnsvs/acoustic_models/__init__.py` | 12,451 | `1d27e9451a8378bbbdd2424b93e2c69969c95fb0b609112db789eb1b642ca041` |
| `nnsvs/acoustic_models/multistream.py` | 34,752 | `35bae759e1602c6501cd2a69599814715fffad9dfa8a1d2a73108261e08c770a` |
| `nnsvs/acoustic_models/sinsy.py` | 6,623 | `896d88e3da18611c20d760060fc1874782b2108c7c8ddcdba7cbf7a527586f53` |
| `nnsvs/acoustic_models/tacotron.py` | 17,378 | `bfa4a14761b81f5896d87c9e0513d45cd895f81c8a505ac62952759945f4778a` |
| `nnsvs/acoustic_models/tacotron_f0.py` | 27,907 | `2b9028ba087e319757da7f10675e2c55973452a1072196326600bb09d8d44253` |
| `nnsvs/acoustic_models/util.py` | 5,262 | `f41a9a9fae980b1845762c1be5470a1f3dd40214b4cd51601185677a39ea80c8` |
| `nnsvs/base.py` | 3,784 | `432360c9268ab04fe33f503ab5ad8a05e648d5be762c6588e70fbfba89479216` |
| `nnsvs/data/__init__.py` | 318 | `29cb4bd2e8ee208b5b310ebad0ab052bb6a9805bc03413b53176dd3cbca2fdcb` |
| `nnsvs/data/data_source.py` | 31,881 | `2d82412750ef2234b1e3109c06db11986684a8ad8e03cbc2b4d3540f28672af9` |
| `nnsvs/diffsinger/LICENSE` | 1,067 | `e6a03425e2e17c52d7ed74f789e9b6a076d73106ad93aa3a02ed821b671d0d4d` |
| `nnsvs/diffsinger/README.md` | 94 | `3bdec2d2f4b5ed370dfaac6095ad20f5b0fe844289f9406d633d3acbbce6d070` |
| `nnsvs/diffsinger/__init__.py` | 115 | `584a1503308180e0e4069feae665fb76a85dd8f9bd90316dd72346656c2640d1` |
| `nnsvs/diffsinger/denoiser.py` | 3,818 | `cec486ade36dfdd36ff0f4f323bc69989b73b7bf4c549fc21bd49158406a0c29` |
| `nnsvs/diffsinger/diffusion.py` | 11,770 | `e1ede1109cafcbb21084f15b91803f1c916354799d0f968c3257dd844f23bf0c` |
| `nnsvs/diffsinger/fs2.py` | 28,175 | `77b0c07f016fe9e7d64f92ec87f78854dafd67faf9bb254ebda27d5f19f950b3` |
| `nnsvs/diffsinger/pe.py` | 14,548 | `63c045de15527840168aa069eeabdd90f782b7f4c9c6635185d0e07ac0a42991` |
| `nnsvs/discriminators.py` | 3,746 | `144685cd11d8afb9d6075584f36e94fa80aff9362a53ba57105290664540e1c1` |
| `nnsvs/dsp.py` | 4,138 | `c1cfa19681359c26b60442c21c886e3d72fd29bf0d7ab635ee2ecb55517970b6` |
| `nnsvs/frontend/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `nnsvs/frontend/ja.py` | 830 | `947686b0819eadd084c21b6f648342a3d981461c27fb27bb135416527b8d92cd` |
| `nnsvs/frontend/zh.py` | 1,121 | `bd81c41cd84c1d5daa0b3a88f7a079814f3611a2aa8122b3199a32d132819004` |
| `nnsvs/gen.py` | 49,738 | `e59d529038308377877a865c3a64d926a0ab4326e96694dda214edca434e6097` |
| `nnsvs/io/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `nnsvs/io/hts.py` | 11,664 | `3edc2f4e8257663aa63b6819b5525636997c7e58d8ccec1cefb6cf6184c506f6` |
| `nnsvs/layers/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `nnsvs/layers/conv.py` | 640 | `42f248fc53c6332058be5790b4731efb19249f77aba7d9d9542b6fb937132443` |
| `nnsvs/layers/layer_norm.py` | 953 | `3f1056d71be55883009c119741f506495711908697c380dac37394abc9281f8e` |
| `nnsvs/logger.py` | 990 | `ec9972f678c1afaf51c8db13d3f3549472020ea6475dd7fd04c3f6c6164951fd` |
| `nnsvs/mdn.py` | 9,902 | `1de225ac8562a3a4d1e6b04cc468de2363a720bb3be78358a8274491592ec7d9` |
| `nnsvs/model.py` | 41,895 | `84d4e137cc87bb21c1dff2bfb02d8c5db461f029b382ccf7822644ed3d96fe97` |
| `nnsvs/multistream.py` | 6,737 | `acd6f598b64d261fb31df4ad21f13ab0e8081d76d12c63f848f3e79d2a90931c` |
| `nnsvs/pitch.py` | 18,624 | `a79099a51faf2e577cc864da500cf82e7624762925971aaaec68c587eb8a2ebd` |
| `nnsvs/postfilters.py` | 17,384 | `3804c559317fe7a14358e477a2d09ebde3c4a475c910eab76b7eacda50e46664` |
| `nnsvs/svs.py` | 37,016 | `ca4776a9b67658bd620541340b3d3dc49100dde21d643abc471af2aeeb69250a` |
| `nnsvs/tacotron/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `nnsvs/tacotron/decoder.py` | 16,660 | `9f1bee500256aed3efffac58ac720a1afa266b6d06e3483737438116991e96db` |
| `nnsvs/tacotron/encoder.py` | 2,409 | `0dc33eb1de7c94e64274f74efa82b9a81def95187cbf94fc717a6cab0258554c` |
| `nnsvs/tacotron/postnet.py` | 1,571 | `246bb4a7e97267eebe5d40c03f4042690176a8e1ac4569759b7bb81f148c3d9a` |
| `nnsvs/train_util.py` | 80,222 | `abc01663b8c4a941b866ae14937173dc22679a4f5814378457b35bf1a53d2007` |
| `nnsvs/transformer/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `nnsvs/transformer/attentions.py` | 8,150 | `12c7c6550aaa78f2ef45a1e67de4273e050167e09fb3b88b4afdb74edbd50c38` |
| `nnsvs/transformer/encoder.py` | 4,282 | `c8ea8dd591f2c1e117bf9a0a16508850e0a593d69072e784d3bfa9c148ff0f10` |
| `nnsvs/usfgan/__init__.py` | 2,281 | `9289a0af5d9f212c3c5a2defa3d51c188b258ccdfb35e957badace3fefb8a405` |
| `nnsvs/usfgan/layers/__init__.py` | 161 | `73c590e3e96b8646f59ac3fb69fd7844edc137048a5bd3622f467e07bec64034` |
| `nnsvs/usfgan/layers/cheaptrick.py` | 7,834 | `0c09d59e64b30ae740c514b55190a4c965c05fbfa9f6e2d5670172bd7eff8edc` |
| `nnsvs/usfgan/layers/residual_block.py` | 12,956 | `a5c52885bf5158f8508dc35e54aa85283361b12be3d18b0eeee5d37c99d20d12` |
| `nnsvs/usfgan/layers/upsample.py` | 6,484 | `dd454e6e5094e77f81d46b7f0c5aa6207ce5c2b9ac49d848e0f125b18e497440` |
| `nnsvs/usfgan/models/__init__.py` | 108 | `454ebe33f0d2058aa7d248c9859b2bd1c7eff4333a7f822e0afbe0ba6d91a419` |
| `nnsvs/usfgan/models/discriminator.py` | 33,567 | `9eefdc9405f48b3b896d1a2b94edd546ba0389635426635ffe75ea6a192ca5b8` |
| `nnsvs/usfgan/models/generator.py` | 18,402 | `a30486158eb02098603d97058d122093a2a8dcb4c5d7ace7cc0d0626e5fa75ce` |
| `nnsvs/usfgan/utils/__init__.py` | 193 | `840132eee4c3daabe744f795fa4f1a68854bc3aa391f21bd867e33ea42c892cc` |
| `nnsvs/usfgan/utils/features.py` | 5,103 | `5d7a83e408e0717a872257a66bc737633d6ffac3e249091ba86a26bf9c92e188` |
| `nnsvs/usfgan/utils/filters.py` | 1,509 | `073b57229270a63741949d891fd703e21a807a020fed4a108066d6790f72ca98` |
| `nnsvs/usfgan/utils/index.py` | 2,349 | `9a780db261a37cd08fd3210931e452d67f2838e10255038c0ac8ee59f7f43a97` |
| `nnsvs/usfgan/utils/utils.py` | 4,239 | `bf29b58cdcbfe2cb6eb1f8932283ce52a8a38a99086ce7535ea44ec217553b90` |
| `nnsvs/util.py` | 13,862 | `841a36bfea96468084734bd18c41ab2756c46f40da682b473ead04f40ad922e5` |
| `nnsvs/version.py` | 22 | `0b9836677c791fc4de92faa4b9e8e4106c87db7c290a7d71d10636cfaf874ad1` |
| `nnsvs/wavenet/__init__.py` | 923 | `810e71bb7cfed54e33ad946ee6cd7dbaebbb47e31c15688da36b08bc7fe13abe` |
| `nnsvs/wavenet/conv.py` | 2,508 | `1b427a7b98ae1eefbbcdcf6bc4b28935e4cda56c7e71201b261b0e30f3734cd1` |
| `nnsvs/wavenet/modules.py` | 4,640 | `26f492275af94e374cd37509dba9969f7077ae82f4929e07eddcc71298adfdff` |
| `nnsvs/wavenet/wavenet.py` | 5,068 | `02e5b1ba3c8b1420170d069530efa3d4d0f3037ddcda747c8f0dee7af2e8341b` |

## Licensed reference-data pins (not vendored)

These NIT SONG070 files are distributed by NNSVS under CC BY 3.0. They are not
runtime dependencies.

| nnsvs file at the pinned commit | bytes | sha256 |
| --- | --- | --- |
| `tests/data/COPYING` | 2,870 | `69d5de47c146740e8823d945494ccba557ec97e8523cc7dd640d4e5768c70c05` |
| `tests/data/label_phone_align/nitech_jp_song070_f001_007.lab` | 47,208 | `e3d140e1cb4cbb6722d05f3ff51adbe61bdc1bb1b3f55afb283df4f2725c0437` |
| `tests/data/label_phone_align/nitech_jp_song070_f001_010.lab` | 56,589 | `cc12f7b43e9bd444902cffd527f1bf6aaa833076a43da0e3cdffa16f83a6458f` |
| `tests/data/nitech_jp_song070_f001_004.lab` | 48,959 | `cbb3e38bb33c3314382f2ba2244ebd32c03467a9e4a64f17a35200b19791389d` |
| `tests/data/nitech_jp_song070_f001_004.wav` | 2,995,238 | `175bb8e0c832d5348f95f36a5597d34e244a51d7f0735ef255dd77a1bcb27444` |
| `tests/data/wav/nitech_jp_song070_f001_007.wav` | 4,147,238 | `1fe84d649a23eed8882fc082752c821c8dac66dfc51cde6ccf12e2df9ef9edac` |
| `tests/data/wav/nitech_jp_song070_f001_010.wav` | 5,990,446 | `4d0c3fbf9e470d620101b10f01b702170afe32121d04b63fb4e0389460b59ffb` |

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `nnsvs/acoustic_models/multistream.py`, `nnsvs/pitch.py`.

The local `nnsvs/dsp.py` compatibility change passes a scalar normalized low-pass cutoff to SciPy instead of a singleton list. The filter order, cutoff, zero-phase filtering and short-signal behavior are preserved.

## Original upstream identities of locally modified files

These immutable upstream SHA-256 identities are distinct from the current redistributed-byte pins above.

- `nnsvs/acoustic_models/multistream.py`: `78ecbf802c246a43527ed6a00427d19f14696df331f726140b4e4ca8b19ca039`
- `nnsvs/dsp.py`: `2928a52769db4455c5a182a4152e7d1028d137109dee272176c02ef47a00d407`
- `nnsvs/pitch.py`: `463a6e3f7c5b615c0f008fc6665505ee3b980c7d4e9cf02f05df15c99f1d4f3f`

The prior redistributed `nnsvs/pitch.py` table identity was `32a6afec1bf581238ee4b7871d0e45259e91ef0896421da54ae69e66855af1a1`; it is retained here as an intermediate local identity, distinct from the upstream identity above.
