# Arranger - vendored source

Upstream: https://github.com/salu133445/arranger at `7de1051c39d0c240eefaf3fa2a7ca24236a52cda` (2023-03-12, the `main`
head when vendored). Paper: Hao-Wen Dong, Chris Donahue, Taylor Berg-Kirkpatrick and Julian McAuley, "Towards Automatic
Instrumentation by Learning to Separate Parts in Symbolic Multitrack Music", ISMIR 2021 (arXiv 2107.05916).

## Terms

| What | Where the terms come from | Terms |
| --- | --- | --- |
| Code | `LICENSE` at the repository root | MIT, "Copyright (c) 2020 Hao-Wen Dong" |
| Pretrained models `models/*/lstm/*/best_model.hdf5` | committed to the same repository; the README says "Pretrained models can be found in the `models/` directory" and states no other terms | MIT (the repository licence; no separate weights terms) |
| Lakh MIDI Dataset (the `lmd` model's training data) | Colin Raffel's LMD page | CC-BY 4.0 |
| Bach chorales (the `bach` model's training data; the documented corpus material) | music21's bundled corpus (upstream's README collects it from there) | public-domain music; music21 BSD-3 |

Nothing is GPL. TensorFlow is not a runtime dependency.

## What is used

Two checkpoints, the paper's bidirectional LSTM with embeddings (`-bi -pe -bp -be -fi`, the flags README and
`scripts/infer_lstm.sh` use; the first-layer kernel's input width 49 = 16 + 16 + 16 + 1 confirms them). The
onset-hint and pitch-hint variants are not provisioned: their hints are computed from the true labels, so they cannot
run on an unlabelled mixture. The Transformer, autoregressive and baseline models are not used.

| Variant | File at the pinned commit | Bytes | sha256 |
| --- | --- | --- | --- |
| `arranger-lmd-bilstm` (Piano, Guitar, Bass, Strings, Brass) | `models/lmd/lstm/bidirectional_embedding/best_model.hdf5` | 1,349,912 | `f8c49e8fccb34654ad3c782f9e50bd6104b00c891018ca8f604a1fcb5d5652f9` |
| `arranger-bach-bilstm` (Soprano, Alto, Tenor, Bass) | `models/bach/lstm/bidirectional_embedding/best_model.hdf5` | 1,349,400 | `89eb1d2027a2624b87c6abb139fcbcb09b98c7327ee93066f21d0caa3080385f` |

The raw.githubusercontent.com copy at the commit is byte-identical to the pinned Git blob. Each holds 30
Keras weights: 325,671 (lmd) / 325,542 (bach) parameters, of which 259,990 / 259,861 are trainable (the 4,097 x 16 beat
table and 129 x 1 frequency table, 65,681 values, are `trainable=False`). PyTorch's LSTM carries a second, recurrent bias
that Keras does not have; it is zero and frozen, so the trainable count is the same as upstream's.

The PyTorch statement lives in `src/arrietty/training/arranger_runtime.py`; nothing here is imported at run time. The
files are retained as the reference for that statement:

| File | sha256 |
| --- | --- |
| `LICENSE` | `75eccba666935a21f51d743cdb1275ed881b71fea2381fb9639c62b3cf81d468` |
| `arranger/config.yaml` | `72208d7ce652150271fdc93f68342ccd4f4b501b9e241753a8ac49f2c018cda1` |
| `arranger/data/collect_bach.py` | `59a2876286a90dcfb1fb41ad42f71e869420e73a6d3f357d0a40473c947542af` |
| `arranger/data/collect_lmd.py` | `e4347827a8752f806aad2c67c520d9c4544fa966541f2c5d4b5086ab7f957abf` |
| `arranger/data/preprocess.py` | `6fc7d660b5c07f1857efb7c732e1a7bef706aa39c9a41e744001bfe19ca8c0a1` |
| `arranger/lstm/infer.py` | `3d7afa74efba8b336af03101cd2993a5fdb713d93dd1cdfe1e9f4058a16b1ec4` |
| `arranger/lstm/model.py` | `3c7145391de525dc0f5acbbd466c26ddf3dbc38630ad4388030f8b7d2971f847` |
| `arranger/lstm/train.py` | `7758110087fa69978965321a19a6bf7ce7e2c099dce02c3d0ac14bc21b7b16d9` |
| `models/lmd/zone/permutation/optimal_boundaries.txt` | `965c5c6798cb80ffe6fd77326989189dfafddb94947784ab9e1c908ccf721ba3` |
| `models/lmd/zone/permutation/optimal_permutation.txt` | `e89cb7333385e6f64f0e0188d2a12c67778347ec11fb9da182aaca7cced8937d` |

The zone-model files are kept as evidence of the Lakh label order: the learned pitch zones, top to bottom, are labels
4, 3, 0, 1, 2, i.e. Brass/Strings high, Bass lowest, matching `config.yaml`'s Piano, Guitar, Bass, Strings, Brass.
