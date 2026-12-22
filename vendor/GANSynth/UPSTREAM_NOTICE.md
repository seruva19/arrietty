# GANSynth upstream notice

This directory is a subset of `magenta/magenta` at commit
`c15687ebd1c1cc12658cd468c737d3c24c02b918`, retained under Apache-2.0. It contains the
GANSynth configuration and implementation-bearing files that define Arrietty's
TensorFlow-free PyTorch restatement. Training entry points, generated caches, tests,
and unrelated Magenta models are intentionally omitted.

The supported checkpoint is Magenta's released `all_instruments.zip`, object generation
`1547676646264045`, 182,534,204 bytes, MD5 (base64)
`khCXD0wR3gRdGGLAPlsS1w==`. The archive contains no separate licence file. Arrietty
therefore classifies the checkpoint as conditional under Magenta's repository-wide
Apache-2.0 licence rather than asserting independent weight terms.

The native runtime restates the full-resolution progressive generator and discriminator,
Mel-IF signal path, auxiliary pitch losses, Wasserstein gradient penalty, TF1 Adam
slots, and generator EMA. TensorFlow `tf.nn.moments` stops the batch mean inside its
squared-difference variance path: the PyTorch minibatch statistic uses `mean.detach()`.
This leaves values and first derivatives unchanged but is required for the Hessian used
by the outer gradient-penalty derivative.

## Retained files

| File | SHA-256 |
| --- | --- |
| `LICENSE` | `a30c2cd4cb07a8e50d1bb73b2b5f3babb4a54169f35adebfb28bdef7cab8a30a` |
| `README.md` | `cd144c8b5757503ada8e8edc481aa83f867c6fd3bbab7d0e11244aef0342c87e` |
| `configs/mel_prog_hires.py` | `b73fe20c47707ea1de79bb06dba8c1bd97aa54c10c5c3031bbc73b14e2b9b039` |
| `lib/data_helpers.py` | `39eca09744e841ad8fe4c312ebfe33d9581cb8ac32db140a1d67c89246ef9cd0` |
| `lib/data_normalizer.py` | `f2dd81f3edc2bef96d3caceba9f9481283c01b01a3b4a4a7da93d84118c5315d` |
| `lib/datasets.py` | `4c131055f6349ef86e1844c577215671ecebf15e4da93366e2fb2f44056c72c0` |
| `lib/layers.py` | `7b61ecfde994b315a3a07c729470ac1c38e9441ccec666897e2c93631a97c276` |
| `lib/model.py` | `beceae9fed128713dcb090714f0701dba16cfa823184a8efa6339be3954d5498` |
| `lib/network_functions.py` | `c4137c3a222b69aecf16e1c152b0242abf71a79622e271ebe34983c9b838e78b` |
| `lib/networks.py` | `9f8ad827869ed3cfcd636d0e912b2f7adad708fb5e0270cbd2f7b39b72209638` |
| `lib/specgrams_helper.py` | `0b6e1a9735b7c3c5ab9f78d737c91da6b2da5c9920767a5f73d5b78f687ae38a` |
| `lib/spectral_ops.py` | `79491bd183169aac985fcee1489d27974a02239273fa8236591e522283356aae` |
| `lib/train_util.py` | `4dadce6428543abf513f4383a9538c2ea5d6f46d4e937c968fea7ee7a1196c94` |
| `lib/util.py` | `79dc6d32d47d9008d0fd2c1d7032e366bc8ab6407bb434d4e690f042b38235a4` |
