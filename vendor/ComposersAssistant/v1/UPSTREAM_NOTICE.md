# Composer's Assistant 1.1.3 — vendored source

Upstream: https://github.com/m-malandro/composers-assistant-REAPER, release `v1.1.3` (tag commit
`d7381efe0d1493c3d5f5c7857929e011378fd964`). That commit's tree holds only the README, `LICENSE`, `disclaimer.txt` and the
ISMIR 2023 test archive; the plugin's code ships inside the release archive `composers.assistant.v1.1.3.zip`
(402,342,077 bytes, sha256 `977e56f8849073711f35a735cac281f928d095e8e6f71f0b266bcbe8591e3c6a`), under
`composer assistant/`. The upstream hashes below were taken from that archive. The model in the same archive is pinned in
`src/arrietty/assets/composers_assistant.py`.

## Terms

MIT: `license.txt` (kept; it differs from 2.x's only in the copyright years) and the repository's `LICENSE` (the same blob
at v1.1.3 and at 2.x). `disclaimer.txt` (kept, byte-identical to 2.x's) states the models were trained only on MIDI files
marked public domain, CC0 or CC-BY, or used with their authors' permission, and that outputs belong to the user, who is
responsible for them. The archive's `acknowledgments.html` lists those training files and is not vendored.

## Upstream file SHA-256

| File | Upstream SHA-256 |
| --- | --- |
| `license.txt` | `2edfff6fbf7504a5ab3e1bde1d3e71375901f8a130dfe378538baa741b7a26bf` |
| `disclaimer.txt` | `a8c17c2294d182de97eb93f8af23af2ceeaf1400056caaa68aaf2133188f7749` |
| `constants.py` | `b7e68d53ebf31573022c41128431390241b2ac01a243f0cc0583aba4224f73f2` |
| `containers.py` | `8fe989bbfd99fffe3cf3ea552fc59628a8fc8f6e6aacdc7944a5ee0b0e17deb1` |
| `midisong.py` | `315409654d2532eec628d467f9909f6744729cc823a9303d843a6f206030cf39` |
| `preprocessing_functions.py` | `c7359e686769469953020fc6f82c9c241232c6785eefdc65d11c4f6bd3a7712f` |
| `encoding_functions.py` | `8effffee599e5dc2cefaf691616ed4551ae074654568b3779c71d45c67fd0297` |
| `nn_str_functions.py` | `90c386468c9e51a2a06a19d283325ef394840cf52a42f80eb74b8134ff645e68` |
| `nn_training_functions.py` | `756a075fe03808b6457a112051d816d578a536d7394fcc4e0b708b8568b7a935` |
| `tokenizer_functions.py` | `5a1f558ed714b9f8cac8c3a03bf3c4690678adab26f0a929e419dc905268340e` |
| `unjoined_vocab_tokenizer.py` | `3876aa93a10327c16523bf816901e72a1a9476d7fa681105300c431689465d90` |
| `spm_train_functions.py` | `9f2a122d69ce54d4150883af1ec9f54acc39c0cc109c3a1d8da7868f58a31d8c` |
| `myfunctions.py` | `6619049f5bbb409981e201fe0b2d1b0a9442a4b07aeaa6bb533f0de106140f2b` |
| `mymidistuff.py` | `67eea4521cb2a0c231bd4a2630320af6a82f7f3ebaab532a4db7bc6fc47e4806` |
| `mytrackviewstuff.py` | `0593926c67a1b877e6ffb7175234fb6113fd4c23517dd8e91d7028e4835e82f1` |
| `rpr_composer_assistant_functions.py` | `1b1482593cc943cf65b91f6be5916a19e82c7a022ace5cdbb2583ab71ba0c740` |
| `midi_inst_to_name.py` | `5f564071e2afe3f4ee0a8080f6b14ec0bffaba07dafd4e5916893a5cb95a261c` |

Seven files are byte-identical to the 2.x copies one directory up (`containers.py`, `tokenizer_functions.py`,
`unjoined_vocab_tokenizer.py`, `spm_train_functions.py`, `myfunctions.py`, `midi_inst_to_name.py`, `disclaimer.txt`);
they are kept here anyway so that each pipeline is one self-contained directory on `sys.path`. The roles are those of the
2.x files; `rpr_composer_assistant_functions.py` is 1.1.3's name for the module holding `write_to_S_for_variation`.



## Not vendored

The REAPER action scripts, the neural-net server, the pretraining, SentencePiece and evaluation entry points, the dedupe
tools, `nn_input_chunker.py`, `acknowledgments.html`, the pretrained (not fine-tuned) model and the optimizer states.

## Redistributed file SHA-256

| File | Redistributed SHA-256 |
| --- | --- |
| `constants.py` | `e5b3f289bbee99b75d1cba353934107740d579b97146e5ef0ea46ca02e50ed7e` |
| `containers.py` | `8fe989bbfd99fffe3cf3ea552fc59628a8fc8f6e6aacdc7944a5ee0b0e17deb1` |
| `disclaimer.txt` | `a8c17c2294d182de97eb93f8af23af2ceeaf1400056caaa68aaf2133188f7749` |
| `encoding_functions.py` | `8effffee599e5dc2cefaf691616ed4551ae074654568b3779c71d45c67fd0297` |
| `license.txt` | `2edfff6fbf7504a5ab3e1bde1d3e71375901f8a130dfe378538baa741b7a26bf` |
| `midi_inst_to_name.py` | `5f564071e2afe3f4ee0a8080f6b14ec0bffaba07dafd4e5916893a5cb95a261c` |
| `midisong.py` | `315409654d2532eec628d467f9909f6744729cc823a9303d843a6f206030cf39` |
| `myfunctions.py` | `6619049f5bbb409981e201fe0b2d1b0a9442a4b07aeaa6bb533f0de106140f2b` |
| `mymidistuff.py` | `67eea4521cb2a0c231bd4a2630320af6a82f7f3ebaab532a4db7bc6fc47e4806` |
| `mytrackviewstuff.py` | `0593926c67a1b877e6ffb7175234fb6113fd4c23517dd8e91d7028e4835e82f1` |
| `nn_str_functions.py` | `90c386468c9e51a2a06a19d283325ef394840cf52a42f80eb74b8134ff645e68` |
| `nn_training_functions.py` | `756a075fe03808b6457a112051d816d578a536d7394fcc4e0b708b8568b7a935` |
| `preprocessing_functions.py` | `c7359e686769469953020fc6f82c9c241232c6785eefdc65d11c4f6bd3a7712f` |
| `rpr_composer_assistant_functions.py` | `1b1482593cc943cf65b91f6be5916a19e82c7a022ace5cdbb2583ab71ba0c740` |
| `spm_train_functions.py` | `9f2a122d69ce54d4150883af1ec9f54acc39c0cc109c3a1d8da7868f58a31d8c` |
| `tokenizer_functions.py` | `5a1f558ed714b9f8cac8c3a03bf3c4690678adab26f0a929e419dc905268340e` |
| `unjoined_vocab_tokenizer.py` | `3876aa93a10327c16523bf816901e72a1a9476d7fa681105300c431689465d90` |

## Arrietty modifications

The redistributed `constants.py` uses portable training-data and temporary-file paths under `data/` and states the sequence-length constraint without hardware-specific guidance. Its current byte identity is recorded separately from the immutable upstream digest above; executable equivalence to the original release file has not been independently verified.
