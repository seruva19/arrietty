# FluxMusic — vendored upstream snapshot

- **Upstream project:** FluxMusic (Flux that plays music)
- **Upstream URL:** https://github.com/feizc/FluxMusic
- **Pinned revision:** `126bdcedf6df5e0816a8291c8dad2ea808d1a311`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["fluxmusic"]`)
- **Snapshot date:** 2026-09-05
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
  (CC-BY-NC-SA-4.0) — retained at `LICENSE.txt`.
  Embedded third-party license copies retained from the upstream `audioldm2/` subtree:
  `audioldm2/hifigan/LICENSE` (HiFi-GAN, MIT) and
  `audioldm2/latent_diffusion/modules/phoneme_encoder/text/LICENSE` (phoneme/text frontend, MIT).
  The code these two files covered is no longer part of this snapshot (see below); the license
  texts are kept so no license file is ever dropped from a vendored tree.

## How Arrietty uses this tree

Arrietty inserts the repository root on `sys.path`
(`src/arrietty/training/fluxmusic_runtime.py`, `fluxmusic_import_context`) and imports exactly one
upstream symbol: `from constants import build_model`. `constants.py` imports `model.py`, which
imports `modules/layers.py`. Model weights, the AudioLDM2 VAE/vocoder, the official T5 v1.1 XXL encoder and the
CLAP text encoder are all loaded from `checkpoints/fluxmusic/` through `diffusers`/`transformers` —
never from this tree. Training and sampling are implemented natively in
`src/arrietty/training/fluxmusic.py`; the upstream `train.py` entry point is retained as the
sampling-contract reference and is never imported or executed as a script.
`scripts/fetch_vendor_assets.py` uses `model.py` as the presence marker for this
snapshot, and `prepare_fluxmusic_source()` additionally requires `constants.py`.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE.txt` | Upstream license; legally required. |
| `constants.py` | The single import entry point (`build_model`); also a presence check. |
| `model.py` | `FluxParams` / `Flux` definition built by `constants.build_model`; presence marker used by `fetch_vendor_assets.py`. |
| `modules/layers.py` | Transformer blocks imported by `model.py`. |
| `modules/autoencoder.py`, `modules/conditioner.py` | Imported by `utils.py`; kept so the retained loader helpers stay importable. |
| `utils.py` | Upstream `load_t5` / `load_clap` / `load_ae` helpers, kept for users who modify the tree. |
| `train.py` | Exact pinned training/sampling reference, including the `RF` class. |
| `audioldm2/hifigan/LICENSE`, `audioldm2/latent_diffusion/modules/phoneme_encoder/text/LICENSE` | Embedded third-party license texts; never removed. |

## Trimmed from this snapshot

- **Docs / media:** `README.md`, `visuals/` (framework diagram PNG).
- **Upstream training and evaluation entry points:** `sample.py` (upstream CLI sampler), `test.py` (upstream evaluation
  script), `scripts/train_{s,b,l,g}.sh` (launcher shell scripts).
- **Upstream training configs / prompt samples:** `config/16k_64.yaml`, `config/example.txt` — read
  only by the removed `train.py`/`test.py`.
- **Vendored AudioLDM2 subtree:** `audioldm2/` (~3.8 MB, including two 1.3 MB CLAP BPE vocab
  archives) — referenced by the retained upstream trainer, which Arrietty never imports.
  Arrietty computes mel features itself and loads the AudioLDM2 VAE/vocoder from downloaded
  checkpoints. Only its license files are kept, as noted above.
- **Build artifacts:** `__pycache__/` directories.

Users who need any of the removed files should fetch the upstream repository at the pinned revision
above (`git clone https://github.com/feizc/FluxMusic && git checkout 126bdcedf6df5e0816a8291c8dad2ea808d1a311`).

## Arrietty modifications

None beyond this notice and the trim recorded above. The retained source files
come from the pinned revision.
