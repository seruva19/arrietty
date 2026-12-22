# MuseCoco — vendored source

Upstream: https://github.com/microsoft/muzic at `2b8739671ba06f819f31f568b8a79da581aaf6f9`, directory `musecoco/`
(last change to that directory: `0d5b8b4c202f562a8d5fbefd26616c06e5d0d63a`). "MuseCoco: Generating Symbolic Music
from Text" (Lu et al., 2023, arXiv:2306.00110).
Weights: `XinXuNLPer/MuseCoco_attribute2music` at `8d9df584e3e09da88601546e7980323221f12644` and
`XinXuNLPer/MuseCoco_text2attribute` at `3a4f5610206240f6d81971a0e69f7489dcc8ba2e`; digests in
`src/arrietty/assets/musecoco.py`.

## Terms

| Component | Where it comes from | Terms |
|---|---|---|
| All vendored code and data files | microsoft/muzic | MIT, `LICENSE` (Copyright (c) Microsoft Corporation) |
| `linear_mask/linear/attention_layer.py`, `causal_linear_attention.py` | adapted from fast-transformers (Idiap) | MIT, `incl_licenses/LICENSE_fast_transformers` |
| `linear_mask/command_seq_generator.py`, `interactive_dict_v5_1billion.py` | adapted from fairseq (Facebook) | MIT (file headers) |
| `midi_data_extractor/utils/magenta_chord_recognition.py` | Magenta | Apache-2.0 (file header) |
| Attribute-to-music weights | `XinXuNLPer/MuseCoco_attribute2music` | Apache-2.0 (model card licence tag; no licence file) |
| Text-to-attribute weights | `XinXuNLPer/MuseCoco_text2attribute`, fine-tuned from `bert-large-uncased` | Apache-2.0 (card tag); BERT Apache-2.0 |

Both model cards carry an Apache-2.0 metadata tag; neither repository includes a LICENSE file or card text stating
terms. The code repository is MIT. The paper trains the attribute-to-music model on MIDI collections including Lakh MIDI
and MetaMIDI, some without clear licences for the MIDI files. The backend therefore marks commercial use conditional:
the metadata tag is the only statement of model terms, and the training MIDI may be unlicensed.

## What is here

Retained files use upstream LF line endings; local changes to `midi_encoding.py` are described under Integration
requirements below. `2-attribute2music_model/midiprocessor/` and
`2-attribute2music_model/midi_data_extractor/` are imported: REMIGEN2 tokens, the attribute extractors and MIDI
decoding. The extractor is the copy in `2-attribute2music_dataprepare/` - the one `extract_data.py` (also here, with its
`config.py`) builds training data with - placed beside `midiprocessor`; the two copies upstream ships differ (below). `data/truncated_2560/dict.txt` is the model's vocabulary. The
`1-text2attribute_model/` JSON files name and size the classifier's 60 heads. The remaining Python files (`linear_mask/`,
`model.py`, `main.py`, `stage2_pre.py`, `interactive_1billion.sh`, `predict.sh`) are what `arrietty.training.musecoco_runtime`
restates; they import fairseq or Transformers 4.26 and are never imported.

| File | Redistributed SHA-256 (LF-normalized text) |
| --- | --- |
| `1-text2attribute_model/data/att_key.json` | `8be36050b25a123dcf4109e090b00c6abe3465638b9c2c9d971da24b6a9006b2` |
| `1-text2attribute_model/main.py` | `c6791161644fd4f768a592d17d04bc9789d98f787ce560d796874261a2f63717` |
| `1-text2attribute_model/model.py` | `b855d4cd2e29bacf0f08e717e223d40fb107501712be4257767ca28b9f54c82a` |
| `1-text2attribute_model/num_labels.json` | `758a06181bd3cec223f5d72a5686ffe91959c1f9bd5ee426ba0d936d2bffc105` |
| `1-text2attribute_model/predict.sh` | `98662d452dc6b88f9a7493b753bc272df633516b02b8e238c118078e79b91b3d` |
| `1-text2attribute_model/stage2_pre.py` | `681907a52ee266835d6f98b6a96428310c48320775232cd7d3d73b52f3152a80` |
| `2-attribute2music_dataprepare/config.py` | `acdeb49e1be9402408e3922f4bdf12ba03f44b0fb4e7eba6cd38be700582308e` |
| `2-attribute2music_dataprepare/extract_data.py` | `ae921d6837bf3041358477b6b6180386df7a3f9ebd84498d2710c4691f783456` |
| `2-attribute2music_model/data/truncated_2560/dict.txt` | `9efbf5cfeb4b0e10d586034277aec0be3e4cebde755d6c28d82bebd41a722445` |
| `2-attribute2music_model/interactive_1billion.sh` | `856960b2a67192bc4349f0619671d07ba736cf4c1cf47dee91657f10f04b1c11` |
| `2-attribute2music_model/linear_mask/A2M_task_new.py` | `13d69f27ba8f777a0566572a00722d03921c1c38581bd8716f7777df2adebc90` |
| `2-attribute2music_model/linear_mask/command_seq_generator.py` | `40058c2998aeb10122eab18c1195a5a27d4442fd0ff31c87cf74f6dc04e3e3ce` |
| `2-attribute2music_model/linear_mask/interactive_dict_v5_1billion.py` | `939d687065b8009871164a9a777cfd8b40416ba79d8eff3e4e2b8f3d7454e1ee` |
| `2-attribute2music_model/linear_mask/linear/attention_layer.py` | `10fb3c129300cfc5bc736d926ed788d74cb80909ecbc798672182817eedaf0c7` |
| `2-attribute2music_model/linear_mask/linear/causal_linear_attention.py` | `a9b70729d0b5263b9c40888c8b43c21b97dccbcfd404addd9b680c5d909d3a24` |
| `2-attribute2music_model/linear_mask/linear/transformer.py` | `36304d9f8a377dcadee4eddf6ea129ec22206acfdf0fd5c51f0f322b2ed997df` |
| `2-attribute2music_model/linear_mask/linear/transformer_layer.py` | `689befc1f1cc4197724e9c1326adbf0a4c547c04cd34fa99582aa7e85bb20817` |
| `2-attribute2music_model/linear_mask/linear/transformer_lm.py` | `bb7ac72000e14a4c68b866a6fe821b30c8c0f7d23bc098751741cbbf3024e34d` |
| `2-attribute2music_model/midi_data_extractor/__init__.py` | `57875bf7a0c6b1907faae807fc245bbd06d9cdf108220abe22d6aef844c514ae` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/__init__.py` | `a814c1bcb61cf1587d4ab27e01f99032e3a2a26f4d27c254a00013f7ceacc3cc` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_b.py` | `6283fa07bb10ecb718f98050aa76f6d504318854b15d2657b64aad3451102dc1` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_base.py` | `3dc935c1dfb82c2c47300631fb0a94ec2059db4a204f6de3347bc292de35a71e` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_c.py` | `9eb73bb7094b42a5e7e67feff6e58195bba6c1e8720ca6690428700bade15e1f` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_em.py` | `689478cc7c06a98653be65256db0eaff7c208544e15c0866f08ba87766fcd18a` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_i.py` | `edd94d293264885d43584045c8fb51746e0de79035f53d01cd28b73f363a7217` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_k.py` | `63f29efb4df98e564f45f79c1445e34193e058934263d37eb507e74721ad96c4` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_m.py` | `d6d33bcdad2f7e78a3c703e9d874a8faf81b3463436dd25d3df0c42a34e9a857` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_n.py` | `49a157ca1bdf97f8cfc8188d17f4d32524ace20f5a53027bd91e70bba01167fb` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_p.py` | `24d0a73ec8eb8306bc39c4880bde65098bb8bb63e492ae0a3f62e5419824513f` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_r.py` | `d9b8b82fc09013d2df4cb8ebc24669c62742ccc726cf31a9c3652f1a2d93091a` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_s.py` | `fa9be7efe683b06fdb7abc527549b89ce198a5ab1d8f4d2058c831f6dab46e4d` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_st.py` | `bd02d70f738bf8768a64f54aaccc00655b2706628e05d226ea1805eed32e950d` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_t.py` | `1a69e39c8af74b508df60a12eb703ec15c5f8e1a34dd8412cfca9a2a12ff955a` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_tm.py` | `d7f68a5f47ded2359c61a14a8660c8a0568ceaae06dc4c20db67ea1984de91bf` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/raw_unit_ts.py` | `ff1032def4bbd431a28235e9e7c1bd17ba3347d8b12d0f768b7f86e024b19072` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_b.py` | `773923d7f54b45fb358f3c23bc2ca2f241edcce4ae6fdd21af55d85f15459c4f` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_base.py` | `76aed4c431e25c1134eb2284d6919a841c6bcdf30b4b0c7c2f5cbb717353cf75` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_c.py` | `6c533bc3046f9a99184da9bca81f7b0dd3328fcd30a95abf58583b18c20821bb` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_em.py` | `b8b7f2f4cada1bc809c8337604f3989e05762c50b45205f67ce855ff3685bb3a` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_i.py` | `77d97415421c6e3aa26fd6890f08046f59301daceffb5cf12a3778c3fa720716` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_k.py` | `436f2e483a7e4f83aa52465628c8386cb195e568bc8bd0a5490e00a6ad0759cd` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_m.py` | `eb4c03ce55f93cac703ba868f782d576c226ef81fdaee74484d2d0e0f0018361` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_p.py` | `239678d1f06d91424bee0a3f18c9a8bfb1df7edab9575e4ddef6af99a99f7347` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_r.py` | `ddfa2923d249f47f8c2096bde040acb616bdc594a721d5e9dfbe44e58d557625` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_s.py` | `0d3aed945e12017bd2eed3e7e1f65676ff343760572ca465b36759c7b8bc9f9a` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_st.py` | `c3b0b82c7a714e2bbf6b368a0e4dcd7bac7a616edde4c0d683e75ac0c888f1d6` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_t.py` | `58e1533ac4d02cfd0a7741c7fa30c2ad11c4a89069d543c493b594ee6efd6002` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_tm.py` | `5a2df5def513375773e3a0217329d0247876784196580f1314d9e56c94829b50` |
| `2-attribute2music_model/midi_data_extractor/attribute_unit/unit_ts.py` | `c76ab145111ab1ecf82d23905cb45cde83748bde06b42b2f0ef768b807924de9` |
| `2-attribute2music_model/midi_data_extractor/chord_detection.py` | `f2d334dbd0a57e75b4d9b7a4b3c2b5d743be6ef2650a022c119b00375e2ecaef` |
| `2-attribute2music_model/midi_data_extractor/config.py` | `e085a4db1f30c3346093a9c55678e90a1f1431dd0d92a18f688a0d4629741026` |
| `2-attribute2music_model/midi_data_extractor/const.py` | `2652dd69695757a3e225aa53ffd6ec305aa8902c65646f58b0efda0b78358d14` |
| `2-attribute2music_model/midi_data_extractor/data_extractor.py` | `672a5e209e840d1990818a263edf7d45e8db02864e73cd5e2e7ceea2f9f0cced` |
| `2-attribute2music_model/midi_data_extractor/midi_processing.py` | `cf512f80ff6d79d1950fd4e0092e1f8b4e4679b0553138ee651b906de3ee7e08` |
| `2-attribute2music_model/midi_data_extractor/template.txt` | `d372d13ac76877ddf5593a2db50b7f10a0a7399992363c854b272d084bf6f57d` |
| `2-attribute2music_model/midi_data_extractor/utils/__init__.py` | `10a32518fddc0fcf6b7e05aeeaf55840b5f2261839cb92c4a1984f9cda6bba2d` |
| `2-attribute2music_model/midi_data_extractor/utils/chord.py` | `c79f319224b48cf0fe9094bcb33fb1c291958ccf76f3925915f9c2a4a917343e` |
| `2-attribute2music_model/midi_data_extractor/utils/data.py` | `8a360e74e9296ededaada793c95a1b5b075d4e9d8797e22870be99128146e8e3` |
| `2-attribute2music_model/midi_data_extractor/utils/file_list.py` | `347c0fcd116f474abba5c46b7cc54fbe937bd8f4120a66cfe76b465b7c469267` |
| `2-attribute2music_model/midi_data_extractor/utils/magenta_chord_recognition.py` | `3ac3c313f65ccf544fe3e260a3088743b56ccb65c4a9ae457e1585619268743b` |
| `2-attribute2music_model/midi_data_extractor/utils/melody.py` | `24a1d33ce687d591882eb904ad21ba9ec97cc5a34361ce7bf4ab10e9ac306ad3` |
| `2-attribute2music_model/midi_data_extractor/utils/pos_process.py` | `ae721afaf7c6df1afe91c301316319f0d4e4fd66138f693317636396fbc51752` |
| `2-attribute2music_model/midi_data_extractor/utils/random.py` | `5a01ea1376c923e6130b6193b3035b51776c34603af66b1640994c4178f55bfb` |
| `2-attribute2music_model/midi_data_extractor/utils/remigen_process.py` | `10b0266d6adca853de6e55da4347a27f2982c89b3ce7b88c2a26a32f7c4d92f6` |
| `2-attribute2music_model/midi_data_extractor/utils/similarity.py` | `d075244def6b3314f208f747f31ba018b39489223611170cb6e62946633168a1` |
| `2-attribute2music_model/midi_data_extractor/verbalizer.py` | `0aa58fd6eef463b72cf958ea671d8c52547393f7de80e3ca3d6c92b18ae26338` |
| `2-attribute2music_model/midiprocessor/__init__.py` | `09cb04c7077998f7bab1f1e2262c5f7569cd2ec24b3c9c57a3600beacc4c58ad` |
| `2-attribute2music_model/midiprocessor/batch_encoding.py` | `976d00213d58a2532661e0d42752934d3c8de8d47e9cfda265b7ee3e19da789f` |
| `2-attribute2music_model/midiprocessor/common_funcs.py` | `92849408a5750a58d06c173fa1c818aa15de19560ac2b221700685cb6855d40e` |
| `2-attribute2music_model/midiprocessor/const.py` | `f59da8c71a9ef8624fd467ed4f7f1fb2dfe93bc239ae013526f6bc95cf8cdacd` |
| `2-attribute2music_model/midiprocessor/cut_utils.py` | `4a68cde43c7354eb3670d6dddd9f5f8af029067c460484a9a5c4924f513fe251` |
| `2-attribute2music_model/midiprocessor/data_utils.py` | `945e89e9ab9bd7f53952bcf5642bcfcf05decd712b1ecda2128cea69cad6b122` |
| `2-attribute2music_model/midiprocessor/enc_basic_utils.py` | `6ed1c8eaab425de74366a78fbb933251347ed66b2e3a352fe4ecbc27dea95f39` |
| `2-attribute2music_model/midiprocessor/enc_remigen2_utils.py` | `911bef78144211bce8a8254829acdbdf5a8a54468e24ec837822f27368285213` |
| `2-attribute2music_model/midiprocessor/enc_remigen_utils.py` | `2b9ddcf060af58afa4affcc0c8911254cc6dacba376489aed91ac30e0a12cf71` |
| `2-attribute2music_model/midiprocessor/inst_sorting.py` | `1ecb3c17746bd18fdb9b8154454ec6a5cad69d7212aa6b5a322c7727edffbc0c` |
| `2-attribute2music_model/midiprocessor/key_profile.pickle` | `41fa42ec71520ff4da563a8e0194cb945cb474d21bff3009cb4ea1b2041a4a03` |
| `2-attribute2music_model/midiprocessor/keys_normalization.py` | `12a783962066d548939ae83749926da6189e2bd00b35b692fbdd1d6ec6cb4b8d` |
| `2-attribute2music_model/midiprocessor/midi_decoding.py` | `824388896556b3cde0b63161d7b4f74a2a50dcdbff7622dadb014c00557e795f` |
| `2-attribute2music_model/midiprocessor/midi_encoding.py` | `eb21924bf06fde7e04df2082480b371973e0467e0cdd953e85f77dbd6d0fe311` |
| `2-attribute2music_model/midiprocessor/midi_utils.py` | `c505a39e8ba03f5263622262ac01c908541a6a11ac14201547074652b3547436` |
| `2-attribute2music_model/midiprocessor/note_sorting.py` | `9ccfd6c3872064884ff47358bbd7e7039851c1565bfaf6f39cf50839d7d5f45c` |
| `2-attribute2music_model/midiprocessor/version.py` | `a4438a1fc450f587a9618348614cb7dc4f3e635463e0900ca92b5572fe5f2028` |
| `2-attribute2music_model/midiprocessor/vocab_config.py` | `990d2cc070ab6bfc20c556687a852d511c46f2a9bef354398056a1284300c9dd` |
| `2-attribute2music_model/midiprocessor/vocab_manager.py` | `0c0b44cfb7c96d5b75f604dcb67f4d30fe331e616827d2f4b21be6833b936f1c` |
| `LICENSE` | `c2cfccb812fe482101a8f04597dfc5a9991a6b2748266c47ac91b6a5aae15383` |
| `incl_licenses/LICENSE_fast_transformers` | `db2b1cdf9bda73650d860da722095b8f3a817be008e94e3522bad2c40979915d` |

## Integration requirements

`midi_encoding.py` differs from the pinned upstream file (upstream SHA-256
`0239bddd88bbcb626f7938f23521234ea37f80cd4467f3985bff6b18313751cd`).
The local implementation loads the bundled key profile through a restricted unpickler
and requires a finite numeric NumPy array with shape `(24, 12)`. It also omits inactive
commented alternatives and describes unsupported encodings without work-status markers.
Active conversion branches and exceptions are unchanged by these comment edits.

The two released models are restated without runtime fairseq or fast-transformers dependencies
and load converted safetensors strictly. The attribute-to-music checkpoint is a 24-layer,
2048-wide linear Transformer with 24 heads, an 8192-wide feed-forward block, pre-LayerNorm,
sinusoidal positions, and an untied output projection. Provisioning verifies every staged file
by size and SHA-256 and removes the raw checkpoint and classifier pickle after conversion.

Upstream training and interactive inference use positions offset by one token around `<sep>`;
both conventions remain explicit configuration choices. Training data uses REMIGEN2, so the
data-preparation extractor is vendored instead of the incompatible evaluation copy. The
runtime aliases the miditoolkit 1.x container path only while vendored code executes. The
classifier remains release-only because Arrietty training rows contain MIDI rather than its
synthetic text-label corpus.

