# Music Transformer upstream notice

This directory is the source reference for Arrietty's TensorFlow-free implementation of Magenta's score2perf Piano Transformer.
It is not imported at runtime.

## Provenance and terms

- Magenta source: `magenta/magenta` commit `c15687ebd1c1cc12658cd468c737d3c24c02b918`, Apache-2.0.
- Tensor2Tensor source: release `v1.15.7`, commit `15ea434070b341e36b356ff7224ba7d247cac8a4`, Apache-2.0.
- Included files are the score2perf encoders/problem definitions and the Tensor2Tensor Transformer, attention,
  modality, learning-rate, optimization, and Adafactor files that define the implementation. The two upstream
  Apache-2.0 licence files are preserved.
- Released checkpoints come from
  `https://storage.googleapis.com/magentadata/models/music_transformer/checkpoints/`. They contain no separate licence
  file; Magenta's repository-wide Apache-2.0 licence and README statement are the available terms.

Retained source files are byte-pinned here:

| Path | SHA-256 |
| --- | --- |
| `LICENSE` | `a30c2cd4cb07a8e50d1bb73b2b5f3babb4a54169f35adebfb28bdef7cab8a30a` |
| `magenta/models/score2perf/datagen_beam.py` | `87e0fbf56ae5e7ede29ae305539449ebcfd1495bd178ddb6d3d3e54c5cdd0f29` |
| `magenta/models/score2perf/modalities.py` | `7fea092e88e54ea6b89ed785490c9470bf57e6cb3ce3033e36e578f24b5b59e7` |
| `magenta/models/score2perf/music_encoders.py` | `df6619de30d12d88f645b223bac604107ce225d047999e826a6d4fd4a6bda047` |
| `magenta/models/score2perf/README.md` | `75445503110387ef32149dad1d8cabf148bb1bbc5e8801eb89c119163e4c8246` |
| `magenta/models/score2perf/score2perf_hparams.py` | `6b0b377500ba5fc4c3d3f994e2d321ea8ecf3c2b94c22a2fad7452fa32df38d2` |
| `magenta/models/score2perf/score2perf.py` | `435861159952f69f947ea7d5908580d19e230068d1c2d278b93815a16fb97675` |
| `tensor2tensor/LICENSE` | `8c6db340475136df3c1201d458fa5755698eace76e510471ecc9d857d6083dac` |
| `tensor2tensor/layers/common_attention.py` | `3874428ca808ef7795e2dbdf25d26c317690ed349d22635cb8f8650ebb4b2d2e` |
| `tensor2tensor/layers/common_layers.py` | `6187bcd74a5ee3c46af40272a8e6e1d927e7a146b91765a8c0b507056a217a9e` |
| `tensor2tensor/layers/modalities.py` | `c5fa5da7a04414391a6670cd6a4080c9d203cfe96ff1fe86115102b48d24b580` |
| `tensor2tensor/layers/transformer_layers.py` | `ad191eef47fed54daef8efe981468404ae8beef040e1f730a9ef4a7434f13e88` |
| `tensor2tensor/models/transformer.py` | `0f45fd2aaf28f6d6b0b5542dfc2b90e3409318febe650bd4c68066021150b57a` |
| `tensor2tensor/utils/adafactor.py` | `47a058894b7388df7790e8dc9f9dcf432067c2ee177974c8707b0129c49aae73` |
| `tensor2tensor/utils/learning_rate.py` | `5b80acf3fffc13235d9fbad3d3ec83515917193f94d3d5b977f128fdd1331b42` |
| `tensor2tensor/utils/optimize.py` | `a316f5ae72333e92421b709b5a37d107f2f11f8eb06f75b1d3cef8d7436032a5` |
| `tensor2tensor/utils/t2t_model.py` | `e113cf6f20244b62e6708a01007ecc5d6cf2fb47b405f0f017deed2d4599b725` |

Pinned checkpoint artifacts:

| Checkpoint file | Bytes | SHA-256 |
| --- | ---: | --- |
| `unconditional_model_16.ckpt.index` | 7,604 | `512b9fec519de8e55e25256408201b3939e9d498008c54af5cb2bc2fef03bd29` |
| `unconditional_model_16.ckpt.data-00000-of-00001` | 203,152,624 | `d2b51fd9756a004469ef755274580d7edeac0cf7b015a1fe7c9c260fd3ac4dc6` |
| `melody_conditioned_model_16.ckpt.index` | 18,427 | `21a80015a495c9f249c42146110c3155f521f17deab61db8a5c9bf9781b78610` |
| `melody_conditioned_model_16.ckpt.data-00000-of-00001` | 474,065,848 | `99681b44ca42a41b7e964c45772de925f6c2001454655450169f47cdfeec829b` |

The checkpoints report global steps 1,809,000 (unconditional) and 350,400 (melody-conditioned). All model variables
map in both directions with no missing or unused checkpoint model tensors. Target and melody vocabularies are 310 and
92 tokens respectively.

## Runtime contract

The implementation follows `transformer_tpu`: 16 layers, width 512, 8 heads, 2048-wide
feed-forwards, pre-norm residual blocks, absolute sinusoidal positions, and float32 padded
cross-entropy. The unconditional model shares its target embedding and softmax. Data conversion
uses score2perf's 100 Hz performance encoder and 10 Hz absolute melody encoder. Adafactor keeps
the checkpoint's resumed decay, factored row/column orientation, update clipping, and
parameter-RMS scaling.

## Melody conditioning and exported arrangements

Score2perf's melody datagen infers a melody instrument and then removes it from the performance target. The model
therefore predicts accompaniment, not a duplicate full performance. Arrietty preserves that training contract and
copies the conditioning melody into a separate MIDI track only when exporting a product result, yielding a complete
audible arrangement while leaving model tokens unchanged.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `tensor2tensor/layers/modalities.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `tensor2tensor/utils/t2t_model.py`.
