# Upstream notice — Mustango

- **Project:** Mustango (AMAAI Lab / DeCLaRe Lab) — controllable text-to-music latent diffusion
- **Upstream:** https://github.com/AMAAI-Lab/mustango
- **Pinned revision:** `22348841584467cae584b0e7864327b379925e01`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["mustango"]`)
- **Snapshot date:** 2026-09-05
- **License:** MIT — `vendor/Mustango/LICENSE`
- **Embedded third-party license:** the vendored fork of Hugging Face `diffusers`
  (needed for `UNet2DConditionModelMusic`) ships under Apache License 2.0 —
  `vendor/Mustango/diffusers/LICENSE`. The `audioldm/` package is derived from
  AudioLDM/CLAP sources redistributed by upstream under the same MIT LICENSE.

This directory is a trimmed snapshot: it keeps only what Arrietty imports or reads
at runtime for the `mustango` backend.

## How Arrietty uses this tree

`src/arrietty/training/mustango_runtime.py` prepends `vendor/Mustango/diffusers/src`
and `vendor/Mustango` to `sys.path` and imports:

- `models.MusicAudioDiffusion` (the diffusion model; pulls in `layers.layers`,
  `tools.torch_tools`, `audioldm.*` and the vendored `diffusers`)
- `mustango.MusicFeaturePredictor` (beat/chord control prediction; pulls in
  `modelling_deberta_v2`)
- `audioldm.audio.stft.TacotronSTFT`, `audioldm.variational_autoencoder.AutoencoderKL`
- `diffusers.DDPMScheduler` from the vendored fork

Presence markers: `scripts/fetch_vendor_assets.py` and
`training/mustango_runtime.py` check `vendor/Mustango/models.py` and
`vendor/Mustango/diffusers/src/diffusers/` — both are retained. Model configs and
weights are **not** read from this tree; they come from `checkpoints/mustango/`.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE` | MIT license text (legally required) |
| `models.py` | `MusicAudioDiffusion` / `AudioDiffusion`, imported by Arrietty |
| `mustango.py` | `MusicFeaturePredictor`, imported by Arrietty |
| `modelling_deberta_v2.py` | DeBERTa-v2 token-classification/regression head imported by `mustango.py` |
| `tango.py` | small sibling wrapper module over `models.py`; kept as an upstream import target |
| `layers/` | `layers.layers` — chord/beat tokenizers and embeddings imported by `models.py` |
| `tools/` | `tools.torch_tools.wav_to_fbank`, used by `models.py` and by Arrietty's data pipeline |
| `audioldm/` | whole package (STFT, VAE, CLAP, HiFi-GAN, latent diffusion) plus its data files: CLAP `model_configs/*.json`, `bpe_simple_vocab_16e6.txt.gz`, `audioset_textmap.npy` |
| `diffusers/src/`, `diffusers/LICENSE`, `diffusers/setup.py`, `diffusers/pyproject.toml`, `diffusers/setup.cfg` | the vendored diffusers fork placed on `sys.path`; packaging files document its dependency set |
| `configs/` | small upstream model/embedding config files (JSON/YAML) |
| `requirements.txt` | documents the upstream dependency set cited by Arrietty extras |

## Trimmed from this snapshot

- **Docs and media:** `README.md`, `index.html` (project page), `img/` (schematics,
  favicons, saved web page), nested `diffusers/README.md`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `PHILOSOPHY.md`, `CITATION.cff`, and the per-package
  `README.md` files under `diffusers/src/diffusers/`.
- **Demo / packaging-for-release:** `predict.py` and `cog.yaml` (Cog demo),
  `inference.py` (upstream CLI demo), `train.py` (upstream training script;
  Arrietty trains natively), `diffusers/Makefile`, `diffusers/MANIFEST.in`,
  `diffusers/_typos.toml`, `diffusers/docker/`, `diffusers/scripts/`,
  `diffusers/utils/` (release tooling), `diffusers/src/diffusers.egg-info/`.
- **Tests:** `diffusers/tests/`.
- **Examples:** `diffusers/examples/`, `diffusers/docs/`.
- **Evaluation:** `audioldm_eval/` (FAD/KL metric suite), `utils/` (dataset
  preparation, augmentation and evaluation scripts).
- **Sub-project with data/checkpoints/outputs:** `beats_model/` (beat-annotation
  training project including `data/`, `results/`, `saved/` and a notebook).
- **Sample media:** `samples/` (~18 MB of generated audio from several systems).
- **Build artifacts:** all committed `__pycache__/` directories and `.pyc` files.

Users who need any of the removed material should fetch the upstream repository at
the pinned revision above.

## Arrietty modifications

The vendored CLAP `open_clip/utils.py` no longer invokes `pip` from `save_p` when
the optional DeepDiff package is absent. It raises a conventional `ImportError`
instead, keeping dependency installation outside model execution. Arrietty's
Mustango training and generation paths do not call this serialization helper.
Inactive comments containing machine-specific paths were removed from the
retained CLAP and Diffusers helpers.
The retained CLAP audio demo removes unconditional interactive debugger stops so
its existing preprocessing and embedding example can run non-interactively.
CLAP local-webdataset preparation requires the existing `--datasetpath` argument
explicitly and resolves local manifest entries beneath that root.
The music embedding layer omits an unused Matplotlib import; its tensor operations
do not require the plotting package.

`layers/layers.py` omits inactive debug and alternative implementation comments and one standalone inert debug string expression; active tensor, embedding and tokenization behavior is unchanged.

`audioldm/clap/training/train.py` describes evaluation pair-matrix scaling directly;
the full similarity calculation and executable code are unchanged by these comment edits.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `diffusers/src/diffusers/utils/dynamic_modules_utils.py`, `modelling_deberta_v2.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `audioldm/clap/open_clip/timm_model.py`, `audioldm/latent_diffusion/attention.py`, `audioldm/latent_diffusion/openaimodel.py`.
