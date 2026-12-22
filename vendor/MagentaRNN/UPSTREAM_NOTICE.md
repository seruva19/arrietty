# Magenta RNN bundles (Performance RNN, Melody RNN) - vendored source

Upstream: https://github.com/magenta/magenta (`magenta/models/{performance_rnn,melody_rnn,shared}`, `magenta/pipelines`)
at `c15687ebd1c1cc12658cd468c737d3c24c02b918` (2026-01-06, "Update status to indicate repository is archived"; the
`main` head of the archived, read-only repository when vendored). Papers: Ian Simon and Sageev Oore, "Performance RNN:
Generating Music with Expressive Timing and Dynamics", Magenta blog, 2017; Oore, Simon, Dieleman, Eck and Simonyan, "This
Time with Feeling: Learning Expressive Musical Performance", Neural Computing and Applications 2018 (arXiv 1808.03715);
Elliot Waite, "Generating Long-Term Structure in Songs and Stories" (Lookback RNN), Magenta blog, 2016.

## Scope

One backend, `magenta_rnn`, with a `model_variant` over the four released bundles whose network is the plain
`events_rnn_graph` stack (BasicLSTMCell layers + linear output, no attention, no residual connections) and whose
encoder/decoder lives in note_seq:

| Variant | Bundle | Encoding | Network |
| --- | --- | --- | --- |
| `performance-rnn-dynamics` | `performance_with_dynamics.mag` | one-hot over 388 performance events (32 velocity bins) | 3 x LSTM 512 |
| `performance-rnn` | `performance.mag` | one-hot over 356 performance events | 3 x LSTM 512 |
| `melody-rnn-basic` | `basic_rnn.mag` | one-hot over 38 melody events (MIDI 48-83, note-off, no-event) | 2 x LSTM 512 |
| `melody-rnn-lookback` | `lookback_rnn.mag` | lookback: 121 inputs, 40 classes | 2 x LSTM 512 |

Not provisioned, with the reason read from the bundles (variable lists) and the code:

* Attention RNN (`attention_rnn.mag`), Drums RNN (`drum_kit_rnn.mag`), Improv RNN: `AttentionCellWrapper` variables
  (`RNN/AttentionCellWrapper/Attention/AttnW`, `AttnV`, ...) - a different cell that would need its own restatement.
* Polyphony RNN (`polyphony_rnn.mag`, 3 x LSTM 256, 259 classes): the same network, but its encoder
  (`polyphony_encoder_decoder.py`, `polyphony_lib.py`) is magenta code rather than note_seq's; it can be added as a fifth
  variant by restating those two files.
* Pianoroll RNN-NADE: a NADE output layer, a different model.
* The conditioned Performance RNN bundles (note density / pitch histogram) and the modulo encoding: additional control
  inputs or a different encoder; left out to keep the scope to the unconditioned models.

## Terms

| What | Where the terms come from | Terms |
| --- | --- | --- |
| Code | `LICENSE` at the repository root; every vendored source file carries the Apache header | Apache-2.0 |
| Bundles `performance_with_dynamics.mag`, `performance.mag`, `basic_rnn.mag`, `lookback_rnn.mag` | `download.magenta.tensorflow.org/models/` (a Google Cloud Storage bucket), linked from `magenta/models/performance_rnn/README.md` and `magenta/models/melody_rnn/README.md`. **A bundle is a protobuf holding only the generator id, a description, one checkpoint and a metagraph: no licence field, no licence file; the READMEs state no terms for them.** The only statement covering them is the repository's Apache-2.0 `LICENSE` and the top-level README ("We use TensorFlow and release our models and tools in open source on this GitHub"). | Apache-2.0 asserted repository-wide only; commercial use is therefore marked **conditional** in the production spec |
| Training data of the bundles | Performance RNN: the Yamaha e-Piano Competition MIDI (per the blog post); Melody RNN: "a large corpus with a variety of musical styles" (bundle description), not named. Neither dataset ships with the bundles. | not stated by upstream |
| note_seq (encoder/decoders, `Performance`, `Melody`, MIDI I/O at run time) | PyPI `note-seq`, magenta/note-seq | Apache-2.0 |
| Bach chorales | music21's bundled corpus | public-domain music; music21 BSD-3 |

Nothing is GPL. TensorFlow and Magenta are not runtime dependencies.

## Pins

| Variant | Bundle URL | Bytes | sha256 | GCS md5 | Last-Modified |
| --- | --- | --- | --- | --- | --- |
| `performance-rnn-dynamics` | `http://download.magenta.tensorflow.org/models/performance_with_dynamics.mag` | 25,055,747 | `befa1c7a7ee1d0f854813c277f40981b5763aa172a9982aae034346a76901eb9` | `KYnuk29uwjyWySixz/JjKQ==` | 2017-06-27 |
| `performance-rnn` | `http://download.magenta.tensorflow.org/models/performance.mag` | 24,727,914 | `c2a11de423fdd838fee8f94f71274edefb0ee11022815ef66bbdf7d3a6f0e4bf` | `eaTI8D1mEYQf6VPMG4rGbw==` | 2017-06-27 |
| `melody-rnn-basic` | `http://download.magenta.tensorflow.org/models/basic_rnn.mag` | 13,044,885 | `8726e7427cec1b1a507a8217242e0ffa117c53a4c8d7734fa904e33ee58436ff` | `gSgoQLSOBfb7eABsT1fomA==` | 2016-12-15 |
| `melody-rnn-lookback` | `http://download.magenta.tensorflow.org/models/lookback_rnn.mag` | 13,728,925 | `d99de2ae9af9c9e229b0a6ba820b2fe9eef9a735343ecd2a0e41696fbe718736` | `OpatEO2C3eZ5KuOp55TiTA==` | 2016-12-15 |

Provisioning checks size and sha256,
reads the V1 checkpoint inside the bundle with this backend's own reader (no TensorFlow), saves `model.safetensors` and
`PROVENANCE.json`, and deletes the `.mag` file.

## Vendored files

The PyTorch statement lives in `src/arrietty/training/magenta_rnn_runtime.py`, the pipeline restatement in
`magenta_rnn_data.py` and the generators in `magenta_rnn.py`; nothing here is imported at run time. The retained
reference files are raw.githubusercontent.com copies at the pinned commit:

| File | sha256 |
| --- | --- |
| `LICENSE` | `a778100806f278aa9d80fb7609414d26fae3d29c5e6afcc7bd8b852213061ca6` |
| `README.md` | `75bfc25e4409a9150b67476356d65ea4dc9d902be4de8b17927e44bc038a3909` |
| `magenta/models/melody_rnn/README.md` | `f662ad7a24e7b82235d758e1bd2d8ee8699cb9959e9872dc9d22017c9b7b1f3c` |
| `magenta/models/melody_rnn/melody_rnn_model.py` | `5799c62a7dcdd9c8c8f9ace87df38d69fb7a84f7520dd0496bfd607c3e9eaffb` |
| `magenta/models/melody_rnn/melody_rnn_pipeline.py` | `3b479322c79311db1c922c19aef85b980fe7f3a7e87ac3f27527594276c0b308` |
| `magenta/models/melody_rnn/melody_rnn_sequence_generator.py` | `beeba0a4fbe592807f8d180e667eec99a5c8c6e59e343e2b7981256c0f519817` |
| `magenta/models/performance_rnn/README.md` | `d6c4f5f741c1b9a90f6f642496ace5d2a1f1f81acbe6f29b53323ebfd4717797` |
| `magenta/models/performance_rnn/performance_model.py` | `66aaad63db091d1ab44ac164d4a8b5eb2baa7bb1381847bf1d6af4e6b7eefadd` |
| `magenta/models/performance_rnn/performance_rnn_create_dataset.py` | `6889a21f42ee17b3460a0751ebabfbc8ab7c33d259269276dd7ee58156c9ad84` |
| `magenta/models/performance_rnn/performance_sequence_generator.py` | `358680694d23767f3cdb9d510fd7b491b314b455f51cacaec2d9f615035aa2c2` |
| `magenta/models/shared/events_rnn_graph.py` | `f5686b4f5cc57b664eb9db03b8aaf7c26acee4bc9dbba7da657f2adb5debfb6b` |
| `magenta/models/shared/events_rnn_model.py` | `d3f6d03e780e94b33a1d68cce606a1f191420d0e0598d7e8787228e27a426fba` |
| `magenta/models/shared/events_rnn_train.py` | `c33a1292f65beb582525eedb646b607cc2dd918d83f7ff8eb24776aa498f7183` |
| `magenta/models/shared/sequence_generator.py` | `8f65746242bb09b811393193c830b25e085cf71244846da0d835f5e904dffde5` |
| `magenta/pipelines/melody_pipelines.py` | `800952735d23c0b12083933c08ab2e739566c30893dd8c056fbf5d1e70325181` |
| `magenta/pipelines/note_sequence_pipelines.py` | `fbff8f91d3352f2b75a365101d9941486b6c88d5c3efebe06d928c6313af07af` |
| `magenta/pipelines/performance_pipeline.py` | `4c47853163e7415a6d273eccdc76c35cf822d423d9c57ba44b8780363bdb55df` |

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `magenta/models/shared/sequence_generator.py`.
