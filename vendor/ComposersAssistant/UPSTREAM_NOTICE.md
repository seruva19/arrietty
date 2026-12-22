# Composer's Assistant 2 — vendored source

Upstream: https://github.com/m-malandro/composers-assistant-REAPER at `5bfe5ea735360165446dfe0da23074a1a0cc8b0a`,
`src/Scripts/composers_assistant_v2/` (MIT: `license.txt`, and the repository's `LICENSE`).
Models: release `v2.1.0` - the infill model inside `composers.assistant.v.2.1.0.zip` and the optional small model
`CA.v2.1.0.small.model.optional.download.zip`; see `src/arrietty/assets/composers_assistant.py` for the digests.

## Terms

MIT code and models. `disclaimer.txt` (kept) states the models were trained only on MIDI files marked public domain,
CC0 or CC-BY, or used with their authors' permission, and that outputs belong to the user, who is responsible for them.

## Upstream file SHA-256

The plugin's pure-Python pipeline:

| File | Upstream SHA-256 |
| --- | --- |
| `license.txt` | `b8dd1a0dadb0b35a75a902139182bbacd84e1bca0af880a7fa9dd2b4d1c42b21` |
| `disclaimer.txt` | `a8c17c2294d182de97eb93f8af23af2ceeaf1400056caaa68aaf2133188f7749` |
| `constants.py` | `61198c91c7e73d987857d482cf816664068f9c1ea5377e8e406abc2faed13d00` |
| `containers.py` | `8fe989bbfd99fffe3cf3ea552fc59628a8fc8f6e6aacdc7944a5ee0b0e17deb1` |
| `midisong.py` | `dbce953061211b06254f09cf873735979639ff0d536d78fffcf346e28cc41df4` |
| `preprocessing_functions.py` | `3f80c3168ac9a2a6b0f2d614d890fe75d67fa9956df2acfff86e7be7d1911f19` |
| `encoding_functions.py` | `4a0c6df3f928ab848316d293f5b1a4766cc73f200e4eb125b1b5ded0a975dc04` |
| `nn_str_functions.py` | `fb8b272d457f70022bf7d9c559307cad7888b98cc2358c651d2cd69d7fc7f52d` |
| `nn_training_functions.py` | `1bb798d0c84f9828e7baa4960d82100e933a10c9361fb1e59eb8e77625945a58` |
| `tokenizer_functions.py` | `5a1f558ed714b9f8cac8c3a03bf3c4690678adab26f0a929e419dc905268340e` |
| `unjoined_vocab_tokenizer.py` | `3876aa93a10327c16523bf816901e72a1a9476d7fa681105300c431689465d90` |
| `spm_train_functions.py` | `9f2a122d69ce54d4150883af1ec9f54acc39c0cc109c3a1d8da7868f58a31d8c` |
| `myfunctions.py` | `6619049f5bbb409981e201fe0b2d1b0a9442a4b07aeaa6bb533f0de106140f2b` |
| `mymidistuff.py` | `8002f04d560af56a3f3190d81c71e9211acf91cb10dd3578969f18866e0fa331` |
| `mytrackviewstuff.py` | `8df2c2f3f530379cd5f419650cf106e56cae36bddccb7a4d5f8a3c084778a61e` |
| `rpr_ca_functions.py` | `b5c138f5821a269431d813b062ce74760f35bf707e7bf176339184f25a527be6` |
| `midi_inst_to_name.py` | `5f564071e2afe3f4ee0a8080f6b14ec0bffaba07dafd4e5916893a5cb95a261c` |

`midisong.py` (song model and MIDI I/O), `preprocessing_functions.py` (MIDI to the measure-quantised song),
`encoding_functions.py` (a song with masked track-measures to the model's input and label strings),
`nn_training_functions.py` (upstream's infill fine-tuning example builder), `unjoined_vocab_tokenizer.py` with
`spm_train_functions.py` (the vocabulary the released models use, built in code), `nn_str_functions.py` (splitting model
output by `<extra_id_N>`), and `rpr_ca_functions.py` (`write_to_S_for_variation`, which writes one generated
track-measure back into the song).

## Not vendored

The REAPER scripts and effects, the XML-RPC server, the pretraining and SentencePiece training entry points, the
dedupe tools and the ISMIR test archive.

## Redistributed file SHA-256

| File | Redistributed SHA-256 |
| --- | --- |
| `constants.py` | `400b972bbd1177abc354bc9b4e2a6c232330b77aaec990f157928afe3ebd68dc` |
| `containers.py` | `8fe989bbfd99fffe3cf3ea552fc59628a8fc8f6e6aacdc7944a5ee0b0e17deb1` |
| `disclaimer.txt` | `a8c17c2294d182de97eb93f8af23af2ceeaf1400056caaa68aaf2133188f7749` |
| `encoding_functions.py` | `4a0c6df3f928ab848316d293f5b1a4766cc73f200e4eb125b1b5ded0a975dc04` |
| `license.txt` | `b8dd1a0dadb0b35a75a902139182bbacd84e1bca0af880a7fa9dd2b4d1c42b21` |
| `midi_inst_to_name.py` | `5f564071e2afe3f4ee0a8080f6b14ec0bffaba07dafd4e5916893a5cb95a261c` |
| `midisong.py` | `dbce953061211b06254f09cf873735979639ff0d536d78fffcf346e28cc41df4` |
| `myfunctions.py` | `6619049f5bbb409981e201fe0b2d1b0a9442a4b07aeaa6bb533f0de106140f2b` |
| `mymidistuff.py` | `8002f04d560af56a3f3190d81c71e9211acf91cb10dd3578969f18866e0fa331` |
| `mytrackviewstuff.py` | `8df2c2f3f530379cd5f419650cf106e56cae36bddccb7a4d5f8a3c084778a61e` |
| `nn_str_functions.py` | `fb8b272d457f70022bf7d9c559307cad7888b98cc2358c651d2cd69d7fc7f52d` |
| `nn_training_functions.py` | `92a04d0da519191c44c371bf2df9b204fa6fd72506ed8e806777752c56876a93` |
| `preprocessing_functions.py` | `3f80c3168ac9a2a6b0f2d614d890fe75d67fa9956df2acfff86e7be7d1911f19` |
| `rpr_ca_functions.py` | `ae517da1bdd165ebd1a3e7d90a591cea2fdcde2e3fc9087455594c29b856f9e4` |
| `spm_train_functions.py` | `9f2a122d69ce54d4150883af1ec9f54acc39c0cc109c3a1d8da7868f58a31d8c` |
| `tokenizer_functions.py` | `5a1f558ed714b9f8cac8c3a03bf3c4690678adab26f0a929e419dc905268340e` |
| `unjoined_vocab_tokenizer.py` | `3876aa93a10327c16523bf816901e72a1a9476d7fa681105300c431689465d90` |

## Arrietty modifications

`constants.py` retains the upstream model settings while expressing the
sequence-length constraint without machine-specific hardware guidance and
labeling the existing local path overrides neutrally. Filled machine-local
override examples were replaced by empty configurable examples. Immutable upstream
digests remain in the upstream table above. Inactive parameter and slice
definitions and future-task plans are omitted from the redistributed comments.


<!-- composers-assistant-v1:begin -->
## The 1.1.3 pipeline

`v1/` holds the 1.1.3 plugin's pipeline, which the `composers-assistant-1.1.3-infill` variant runs with; see `v1/UPSTREAM_NOTICE.md`. The files above are 2.x's and are not used for that checkpoint.
<!-- composers-assistant-v1:end -->

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `rpr_ca_functions.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `nn_training_functions.py`.
