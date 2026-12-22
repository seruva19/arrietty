# MLP Singer — vendored source

Upstream: https://github.com/neosapience/mlp-singer at `7f4621ca04ee5e35c0e0a80b1fed785a55a51891` (MIT, `LICENSE`)
Vocoder: https://github.com/jik876/hifi-gan at `4769534d45265d52a904b850da5a622601885777` (MIT, `hifi-gan/LICENSE`),
the submodule MLP Singer pins.

## Terms

The vendored source trees retain their unmodified MIT licence files. Model weights are downloaded separately at runtime and are not included in this distribution. Source licensing alone does not establish the terms for released weights or recordings. Consult the upstream model documentation and applicable terms before using or redistributing downloaded assets.

## What is here

| File | sha256 |
| --- | --- |
| `model/__init__.py` | `2b3d4f1acdeb39c26d797a505e68111f888d2556e00ba459cef5dd38dd2e8803` |
| `model/core.py` | `83a5a2c82cf911c58c671abd27099d9e312a9983f4dc5b80193ce01b4ff2c71b` |
| `model/modules.py` | `24f28333124ed60c1141876e98c2a7b0efd2b1d56c4135b333df496bc36687d6` |
| `data/__init__.py` | `9c4f2326318968ab89282cae7fa40b7eb8fcc4f8fc22a18a787d955cfdc53336` |
| `data/core.py` | `06f6fe4d10eb96ec572ea579b6b5a1737746d0c9cfd8b12c3baba3e2745082c0` |
| `data/g2p.py` | `e8b5ce9011574537f66270dc6d4fea4016fa4582c2317658a74bd0b93aca4912` |
| `data/constants.py` | `de32fc6408fc0afd337e1bae9c59258f1d11ace9492d5fea93dbfa92656eb093` |
| `data/preprocess.py` | `647fbb2939314738051453d02bae4a8ed44cec0356cc216039b07a4a067c8d56` |
| `data/dsp/__init__.py` | `11b9f3128a058a0ef52c9d515d26f5d3cb2dd8970ea4b45a4f06e3b9b9221f79` |
| `data/dsp/core.py` | `8af70a1fdf9a71b7d03cc48c3d073e2b78ce0b49f11757df196e6b849a4c1c24` |
| `data/dsp/stft.py` | `8cc4242bbcd69c3b4ba7eef02a802b8f2b730ae319dcadb8380df91360d4158b` |
| `data/dsp/audio_processing.py` | `cdfbc162cbd1deb3ee2b1d90d5d01bdd25f4e9a615812858db01963d539f8962` |
| `hifi-gan/models.py` | `6b2c446e551fa3f0855cf02d4c4dc178d7046aa6f3cda2b42321658b281673b2` |
| `hifi-gan/utils.py` | `bd93329bf20c16d5226bd9e57d26b1a4afc453fb267081d810a8e0d4ddc73bed` |

The optional upstream `example` recording, MIDI and lyrics are excluded from this distribution. Arrietty's replacement examples in `vendor/ArriettyExamples` are original synthetic media dedicated under CC0; they contain no upstream recording or model output.

## Integration requirements

1. **librosa.** `TacotronSTFT` calls `librosa.util.pad_center(window, n_fft)` and `librosa.filters.mel(sr, n_fft, ...)`
   positionally, while current librosa requires keyword arguments. The files are not edited: after import, those names
   in the vendored modules' namespaces are replaced with wrappers that forward the same values by keyword. The
   arithmetic is untouched.
2. **The training checkpoint.** `checkpoints/default/model.pt` pickles the trainer's `utils.EarlyStopMonitor` beside the
   weights, which `torch.load(weights_only=True)` refuses. It is converted to safetensors once at download, with only a
   stand-in for that class allowed.
3. **Two trees, generic names.** MLP Singer's packages are `model` and `data`; HiFi-GAN's `models.py` does
   `from utils import ...`. Both are imported with their roots on `sys.path` only for the duration, and the names they
   introduced are removed afterwards.
4. **Inputs.** One Korean syllable per MIDI note (a mismatch is an assertion upstream); pitch id `note - 52`, so MIDI
   53..77; onset and coda get 3 frames, the vowel the rest. 22.05 kHz, hop 256, 80 mels, log of magnitude clamped at
   1e-5 - the settings of HiFi-GAN's universal V1.

## Not vendored

`train.py`, `trainer/`, `inference.py`, `utils.py` (checkpoint and config helpers), `data/serialize.py`,
`data/dsp/torch_dsp.py`, the training binaries under `data/bin`, and the rest of HiFi-GAN (training, datasets, the
discriminators). Arrietty restates training and inference around the vendored model, front-end and generator.

## Arrietty modifications

`data/preprocess.py` reads lyrics as strict UTF-8 so Korean text is preserved on Windows regardless of the system code page. Invalid UTF-8 raises a decoding error. Its upstream SHA-256 was `ac2bfbbd928530d413e8a3efe5d86ef148e089791f36d8ee6dbdad090e6e5f7f`; the table above records the redistributed SHA-256.
