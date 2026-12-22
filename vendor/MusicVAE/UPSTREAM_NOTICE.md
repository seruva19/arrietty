# MusicVAE / GrooVAE - vendored source

Upstream: https://github.com/magenta/magenta (`magenta/models/music_vae`) at `c15687ebd1c1cc12658cd468c737d3c24c02b918`
(2026-01-06, "Update status to indicate repository is archived"; the `main` head of the archived, read-only repository
when vendored). Papers: Adam Roberts, Jesse Engel, Colin Raffel, Curtis Hawthorne and Douglas Eck, "A Hierarchical
Latent Vector Model for Learning Long-Term Structure in Music", ICML 2018 (arXiv 1803.05428); Jon Gillick, Adam Roberts,
Jesse Engel, Douglas Eck and David Bamman, "Learning to Groove with Inverse Sequence Transformations", ICML 2019
(arXiv 1905.06118).

## Terms

| What | Where the terms come from | Terms |
| --- | --- | --- |
| Code | `LICENSE` at the repository root; every vendored file carries the Apache header ("Copyright 2025 The Magenta Authors") | Apache-2.0 |
| Checkpoints `cat-mel_2bar_big.tar`, `groovae_2bar_humanize.tar` | `storage.googleapis.com/magentadata/models/music_vae/checkpoints/`, linked from `magenta/models/music_vae/README.md` ("download pre-trained checkpoints from the table below"). **The archives contain no licence file and the README table states no terms.** The only statement covering them is the repository's Apache-2.0 `LICENSE` and the top-level README: "We use TensorFlow and release our models and tools in open source on this GitHub." | Apache-2.0 asserted repository-wide only; commercial use is therefore marked **conditional** in the production spec |
| Groove MIDI Dataset (GrooVAE's training data; the documented drum material) | magenta.tensorflow.org/datasets/groove: "Creative Commons Attribution 4.0 International (CC BY 4.0) License" | CC BY 4.0 |
| Lakh MIDI Dataset (the melody model's training data per the paper; not used here) | Colin Raffel's LMD page | CC BY 4.0 |
| Bach chorale soprano lines | music21's bundled corpus | public-domain music; music21 BSD-3 |
| note_seq (MIDI I/O, quantisation, `Melody` event lists at run time) | PyPI `note-seq`, magenta/note-seq | Apache-2.0 |

Nothing is GPL. TensorFlow and Magenta are not runtime dependencies.

## What is used

The backend supports these two 2-bar checkpoints:

| Variant | Config | Archive | Bytes | sha256 | GCS md5 | Inside |
| --- | --- | --- | --- | --- | --- | --- |
| `musicvae-cat-mel-2bar-big` | `cat-mel_2bar_big` | `cat-mel_2bar_big.tar` (Last-Modified 2018-11-14) | 1,614,858,240 | `328e5afc331be8588495587192aeb99a9663a4ed9040094ea0c6659069f18de7` | `pFSwnNLlxpMovTltdt5zRw==` | `cat-mel_2bar_big.ckpt.{index,data-00000-of-00001}`, global_step 200,000 |
| `groovae-2bar-humanize` | `groovae_2bar_humanize` | `groovae_2bar_humanize.tar` (Last-Modified 2019-05-02) | 64,479,232 | `d7e919dd83d7800b297bbc220f68301ea251f1af622dcc797d25cd795aa09b38` | `Gz6lbRDZ1daRpwWk0F0jTA==` | `groovae_2bar_humanize/model.ckpt-3061.{index,data,meta}`, global_step 3,061 |

The melody archive is mostly Adam slots: 134,571,098 model parameters (encoder BiLSTM 2048 over 90-way one-hot events,
z 512, decoder 3 x LSTM 2048), 57 checkpoint entries. GrooVAE holds 4,085,019 model parameters (encoder BiLSTM 512 over
27 values per step, z 256, decoder 2 x LSTM 256); its checkpoint also carries stale cuDNN `opaque_kernel` tensors that
the upstream graph does not restore - they are ignored, as `tf.train.Saver` ignores them. The PyTorch model's trainable
count equals the TensorFlow variable count in both cases (PyTorch's second LSTM bias is zero and frozen).

Provisioning reads the TensorFlow tensor bundle with this backend's own reader (LevelDB table + BundleEntryProto, no
TensorFlow): the bytes of every model variable equal what `tf.train.load_checkpoint` returns (sha256 per tensor).
Optimizer slots are not read; the archive is streamed, digest-checked and the TensorFlow files deleted after conversion.

The PyTorch statement lives in `src/arrietty/training/musicvae_runtime.py` and the converter statement in
`musicvae_data.py`; nothing here is imported at run time. The retained reference files are:

| File | sha256 |
| --- | --- |
| `LICENSE` | `a778100806f278aa9d80fb7609414d26fae3d29c5e6afcc7bd8b852213061ca6` |
| `magenta/contrib/rnn.py` | `105fc6864fc5508743034a963c8d6f72bf11c14147528b6b8fb48e1f5990ad30` |
| `magenta/contrib/seq2seq.py` | `b12e179a25a4e37d7e13ff436799586d92063d4d49b4964a052d2c1f980f1daf` |
| `magenta/models/music_vae/README.md` | `c36c7d92ffd93eb3ada8503d2342813d08ab37bd96021bc5acd703629bf80d26` |
| `magenta/models/music_vae/base_model.py` | `07322b12ed27afad724db328fb39ae190a7196c80fdeb3a437f8f444304ff248` |
| `magenta/models/music_vae/configs.py` | `2cb93f25acebfc57cd9ad75e520ca2cf433e10cb6a9ec2ef85a6f91cc2194687` |
| `magenta/models/music_vae/data.py` | `0ce4db1f7a932a2220cdd0e2d4d53d7486348c692072c5b35dd4a1a9218cc6b5` |
| `magenta/models/music_vae/lstm_models.py` | `feefc5d76bd408690a2d5fd07f034a544e18f996413436c36084d6bf2d0cc7e5` |
| `magenta/models/music_vae/lstm_utils.py` | `50b014ff46770604689171e81a70214f6c40849b695adc7ac2b8323c6c5abdfb` |
| `magenta/models/music_vae/music_vae_train.py` | `07ef74824ac67c0b9643d632ff7ca6617efc797b4db407a4bf6ca603d4f3aff4` |
| `magenta/models/music_vae/trained_model.py` | `16862f415f07f29db48ce2ba5b5d774d76f3adb4c9341a0a0278cd4bbb61ee83` |
| `magenta/pipelines/melody_pipelines.py` | `800952735d23c0b12083933c08ab2e739566c30893dd8c056fbf5d1e70325181` |
