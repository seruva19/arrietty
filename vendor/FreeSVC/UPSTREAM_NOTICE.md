# FreeSVC - vendored source

Upstream: https://github.com/freds0/free-svc at `79fb57361287c52fa1b7900517a98e40a241d3d3` (2025-07-23, the `main`
head when vendored). Weights: Hugging Face `alefiury/free-svc` at `ab1387ccbe1ed5e44187fd0f06ea52a882917ebd`; ECAPA2:
`Jenthe/ECAPA2` at `207cb6d137c671a12ba820ebec3b719549b06c0f`. Paper: "FreeSVC: Towards Zero-shot Multilingual Singing
Voice Conversion", ICASSP 2025, doi 10.1109/ICASSP49660.2025.10890068, arXiv 2501.05586.

The repository is FreeVC (OlaWod, MIT) extended into a singing model: so-vits-svc's transformer prior encoder with
voiced/unvoiced and coarse pitch embeddings, a language embedding, SPIN content and ECAPA2 speaker embeddings computed
inside the model. Its `LICENSE` is FreeVC's, byte-identical ("Copyright (c) 2021 Jingyi Li").

## Terms

| What | Where the terms come from | Terms |
| --- | --- | --- |
| free-svc code | `LICENSE`, README "The code in this repository is licensed under the MIT License"; GitHub reports MIT | MIT |
| `models/models.py`, `models/modules.py`, `models/commons.py`, `losses.py`, `mel_processing.py` | FreeVC's files (MIT) re-indented, with pitch conditioning, language embedding and encoder selection added; FreeVC's are VITS's (MIT) | MIT |
| `models/so_vits_svc.py` | so-vits-svc's `modules/attentions.py` (VITS's `attentions.py` plus `FFT`) and `TextEncoder`, referenced by upstream at so-vits-svc commit `58865936` (2023-03-13). so-vits-svc's `LICENSE` history: MIT from its first commit (2023-03-10), BSD-3-Clause from 2023-04-11, AGPL-3.0 from 2023-06-14; `emb_uv` and `FFT` are in its first commit | MIT at the copied commit |
| FreeSVC weights `G_00014_0225000.pth` | model card YAML `license: cc-by-nc-sa-4.0`; card and README: research and non-commercial use only, derivatives under the same licence, users must also comply with the training datasets' licences | **CC BY-NC-SA 4.0** |
| SPIN weights (inside the release) | part of the CC BY-NC-SA release; based on fairseq HuBERT base (MIT) | CC BY-NC-SA 4.0 (release), MIT lineage |
| ECAPA2 `ecapa2.pt` | `Jenthe/ECAPA2` model card YAML `license: cc-by-nc-4.0` | **CC BY-NC 4.0** |
| RMVPE `rmvpe.pt` | re-hosted in `alefiury/free-svc`; RMVPE's own release states no licence | **not downloaded**; harvest replaces it |
| FreeVC discriminator `D-freevc-24.pth` | README link to OneDrive; no terms of its own | **not downloaded**; a fresh discriminator is trained |

FreeSVC's training data (AISHELL-1/3, CML-TTS, HiFiTTS, JVS, LibriTTS-R, NUS-48E/NHSS, OpenSinger, Opencpop, PopBuTFy,
POPCS, VCTK, VocalSet) carries its own terms, several non-commercial; the card asks users to honour them.

No GPL code is vendored. Not vendored: `models/content_extractors.py` and `models/speaker_encoders.py` (stand-in modules
export their names; SPIN and ECAPA2 are rebuilt in `src/arrietty/training/freesvc_runtime.py`), `models/spin/` (SPIN's
Lightning training tree), `models/wavlm/`, `models/hifigan/`, `models/speaker_encoder/`, `models/clova/` (with
`ssl_singer_identity`), `models/f0_predictor/` (so-vits-svc's pitch predictors, added there after its MIT period; harvest
is restated in the runtime), `train.py`, `data_utils.py`, `utils.py`, `features.py`, `scripts/`, `Dockerfile`,
`requirements.txt`, and the other `configs/` files. The training loop, data pipeline and conversion are restated in
`src/arrietty/training/freesvc*.py`.

## What is here

The modules the synthesiser, its discriminator and losses need, and the three configuration files Hydra composes into the
release's `hyperparams.yaml`, unmodified:

| File | sha256 |
| --- | --- |
| `LICENSE` | `43fcfdbea442ef0263803ee0c2c131eebcd5c0557dbfaf59f0bd988b2f2d342e` |
| `configs/common.yaml` | `3901cb6d1b847caf88dcc2002ad2ddbc307e27d332bc6258ae473a2ba18abd59` |
| `configs/config.yaml` | `566e697747c52ecbc58088f6936db120d46f9918514440537ede2d49f249be6d` |
| `configs/config-online-spin-language-emb.yaml` | `e8f340c5c26d58228b344a04388b293ee35466a6fdbf1e827312ad27553b756b` |
| `losses.py` | `5aeaf0d53b0c04124f3e3550aec59b0200a6fa670a19078bacfc28ab2466b816` |
| `mel_processing.py` | `e303c9ef4fc7d87c1737abd0463b8ed880e7db1121f4ca26f98255395df42af3` |
| `models/__init__.py` | `b96748da81a139655981d715baeeb1789340ece447f1c17f0bf44d0c9d4a51a8` |
| `models/commons.py` | `fb911e1029b796ad6bdb4d3669e59845e94bdf14b8ec0611796d9ffbf85cb51b` |
| `models/models.py` | `06c736280ff3951b2633afea56c1cc952d9ee28cb4eb3f080eef8838baed07db` |
| `models/modules.py` | `a91f88548c562d43f99c8b147d1057d386142c52076f7264e0279dccb3358305` |
| `models/so_vits_svc.py` | `8a424a5e3d96a5f41cfd406c432e52f3e4aa34f9e390586b1457203f2c5122df` |

The Hub's `config.yaml` and `common.yaml` have the same sha256 as the vendored copies; its `hyperparams.yaml`
(`6c803cda...`) is `configs/config-online-spin-language-emb.yaml` without the final newline.

## Included VITS-derived source

`models/commons.py`, `models/modules.py`, `models/so_vits_svc.py`,
`models/models.py`, `losses.py`, and `mel_processing.py` retain substantial
VITS implementation material. The original VITS MIT copyright and permission
notice, Copyright (c) 2021 Jaehyeon Kim, is retained separately in
[`LICENSES/VITS-MIT.txt`](LICENSES/VITS-MIT.txt). The project-level FreeVC MIT
license naming Jingyi Li does not replace that notice.

Included VITS source is covered by the MIT notice above. Upstream source:
[`jaywalnut310/vits` at `2e561ba58618d021b5b8323d3765880f7e0ecfdb`](https://github.com/jaywalnut310/vits/tree/2e561ba58618d021b5b8323d3765880f7e0ecfdb).
These code licenses do not grant rights to the separately downloaded weights
or their training data.

## Pinned weights

| File | Bytes | sha256 |
| --- | --- | --- |
| `alefiury/free-svc` `G_00014_0225000.pth` | 861,739,692 | `0a132e8cb7656b69064fc705c65daf79cda76be1e435de5a6cb6126802f84b1e` |
| `Jenthe/ECAPA2` `ecapa2.pt` | 108,895,613 | `9b12f6bfdb641297eb7a8c04993d0a62944586e4a1db52cc2ba86aec08980570` |
| `alefiury/free-svc` `spin.ckpt` (reference only, not provisioned) | 500,185,599 | `08b2f5082bc4b4748640a67316feaf4bc577d333d1af7f85cabf5b8fe816f6ee` |
| `s3prl/converted_ckpts@8cad0b370e7e35f8d56951d95d2be036ea85510c` `hubert_base_ls960.pt` (reference only) | 378,864,853 | `efe234bab3e77f0e10277f82094a24ad51fd7e8678b01f36cb0afef5527d3eb9` |

All match the LFS metadata the Hugging Face API reports for the pinned revisions.

## Integration requirements

The release checkpoint contains OmegaConf objects in optimizer parameter groups. Provisioning
uses a constrained weights-only allow-list and converts the required tensors. SPIN is rebuilt
on Transformers, while ECAPA2 uses the statistics stored in the release. RMVPE is not
downloaded; harvest supplies the continuous pitch track. No discriminator is released, so
fine-tuning initializes the upstream `MultiPeriodDiscriminator` afresh. Upstream keeps frozen
SPIN and ECAPA2 modules in training mode. Arrietty retains SPIN training mode but keeps the
frozen ECAPA2 in eval mode to preserve release statistics and support singleton batches. The
backend retains shortest-item crops and prior noise scale 1.

## Arrietty modifications

None to these files.
