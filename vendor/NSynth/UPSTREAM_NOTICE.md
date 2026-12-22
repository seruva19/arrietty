# NSynth upstream notice

This is an inert subset of `magenta/magenta` at immutable revision
`c15687ebd1c1cc12658cd468c737d3c24c02b918` (Apache-2.0). It contains only the
released spectral baseline's architecture, reader/preprocessing utilities, README,
and licence. Arrietty does not import or execute these TensorFlow files.

The official baseline archive was published on 2017-04-06 alongside NSynth commit
`d9077dad25dd22df15d9ffe2eb4887cca74a4198`. Its actual checkpoint is
`baseline-ckpt/model.ckpt-351648`; the README's `model.ckpt-200000` baseline example
is stale. The separately released autoregressive WaveNet is not integrated.

| File | SHA-256 |
| --- | --- |
| `LICENSE` | `a30c2cd4cb07a8e50d1bb73b2b5f3babb4a54169f35adebfb28bdef7cab8a30a` |
| `magenta/models/nsynth/README.md` | `08e3db7dc691e78c4962ba6457bde8368fc9ff2379a03ace9c34433fd98af27b` |
| `magenta/models/nsynth/baseline/models/ae.py` | `c4bd345a0b7b9fc1922e9612d2194a2d0831c2dde34d1f0bd170ccb4e848f8da` |
| `magenta/models/nsynth/baseline/models/ae_configs/nfft_1024.py` | `42bb374e4aa4c60421e97d7de1709a276437f4e7da94af79550a8fcf9a1ba0ca` |
| `magenta/models/nsynth/reader.py` | `ce6d6229582c061a9ba3cdb879cb0797912b033241c804c32d4007232bc808aa` |
| `magenta/models/nsynth/utils.py` | `15b37f17f4ba6c14c3a5e3f67f246ba3df1d78c06667adf8bba7885635280b3c` |

Checkpoint transport identity:

- URL: `https://storage.googleapis.com/download.magenta.tensorflow.org/models/nsynth/baseline-ckpt.tar`
- GCS generation: `1491474019725000`
- bytes: `317559647`
- MD5 (base64): `QJQvsf0yPHSAOEX7gDZ3EQ==`
- CRC32C (base64): `iBLh4w==`

The archive has no separate licence file. Arrietty therefore classifies the weights
as conditional under the repository-wide Apache-2.0 licence and Magenta README's
statement that its models and tools are released open source on that GitHub.

The separate example note `example/bass_synthetic_033-022-050.wav` comes from
Google's [NSynth Dataset](https://magenta.tensorflow.org/datasets/nsynth), not
from the Magenta code or checkpoint archive. Google Inc. publishes the dataset
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and asks users to
cite Engel et al., *Neural Audio Synthesis of Musical Notes with WaveNet
Autoencoders* (2017). The dataset uses commercial sample libraries as source
material; Google's explicit dataset licence governs this example distribution.

- Immutable object: `https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz?generation=1491603911045000`
- Archive: 349,501,546 bytes, MD5 `5e6f8719bf7e16ad0a00d518b78af77d`, SHA-256 `0f9ba5d62beba9ec4612f918d19f5e87a681822f1c566124f05fe8b27a51934c`
- Exact member: `nsynth-test/audio/bass_synthetic_033-022-050.wav`
- Example WAV: 128,044 bytes, SHA-256 `63fed9066731b7044240c8ab98222b12dbadda0520556f5934422e9a51055f28`; mono PCM16, 16 kHz, 4 seconds. The matching `examples.json` row declares pitch 22, velocity 50 and synthetic bass.
