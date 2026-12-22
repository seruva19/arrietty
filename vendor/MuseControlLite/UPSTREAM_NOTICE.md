# Upstream notice — MuseControlLite

- **Project:** MuseControlLite
- **Upstream URL:** https://github.com/fundwotsai2001/MuseControlLite
- **Pinned revision:** `306f561f790b397824259c73bd41fb2acb23a73a`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["musecontrollite"]`)
- **Snapshot date:** 2026-09-05
- **License:** MIT — retained verbatim at `vendor/MuseControlLite/LICENSE`.
  The snapshot embeds no additional third-party license copies.

This directory is a trimmed snapshot of the upstream repository, vendored so that
Arrietty users can read and modify the code that actually runs. Only the files
Arrietty (or the upstream code Arrietty executes) needs at runtime are kept.

## How Arrietty uses this tree

`src/arrietty/musecontrol_runner.py` inserts this directory on `sys.path`, installs
compatibility shims, replaces `config_training` / `config_inference` in `sys.modules`
with an Arrietty-generated config object, and then executes one upstream script with
`runpy.run_path`. `src/arrietty/training/musecontrollite.py` additionally invokes the
feature-extraction and VAE-encoding scripts as subprocesses.
`src/arrietty/vendor_contracts.py` and `scripts/fetch_vendor_assets.py` use
`MuseControlLite_setup.py` as the presence marker for this vendor tree.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE` | Legally required; MIT terms for this snapshot. |
| `MuseControlLite_setup.py` | Model/adapter construction imported by every entry script; also the presence marker checked by `vendor_contracts.py` and `scripts/fetch_vendor_assets.py`. |
| `MuseControlLite_train_all.py` | Executed via `runpy` for the `train-all` mode. |
| `MuseControlLite_train_melody_mono.py` | Executed via `runpy` for the `train-mono` mode. |
| `MuseControlLite_train_melody_stereo.py` | Executed via `runpy` for the `train-stereo` mode. |
| `MuseControlLite_train_audio_only.py` | Executed via `runpy` for the `train-audio` mode. |
| `MuseControlLite_inference.py` | Executed via `runpy` for the `inference` mode. |
| `extract_musical_attribute_conditions.py` | Run as a subprocess to precompute melody/rhythm/dynamics conditions (mono). |
| `extract_musical_attribute_conditions_melody_stereo.py` | Same, for the stereo-melody path. |
| `stable_audio_VAE_encode.py` | Run as a subprocess to precompute Stable Audio latents. |
| `pipeline/` | `stable_audio_multi_cfg_pipe*.py` — the multi-CFG diffusion pipelines imported by the inference and training scripts. |
| `utils/` | `extract_conditions.py`, `feature_extractor.py`, `stable_audio_dataset_utils.py` — imported by the kept scripts. |
| `config_training.py`, `config_inference.py` | Upstream default configuration modules. Arrietty shadows them in `sys.modules` at run time, but they are kept as the reference for the accepted configuration keys and for users running upstream scripts directly. |
| `requirements.txt` | Documents the upstream dependency set cited by Arrietty's extras. |
| `.gitignore` | Upstream ignore rules for locally generated checkpoints/outputs. |

## Trimmed from this snapshot

- **Docs and images:** `README.md`, `Melody_result.png`, `sound-wave.png`
- **Demo media:** `melody_condition_audio/` (seven sample `.mp3` melody references,
  used only by the upstream `config_inference.py` defaults; Arrietty supplies its own
  reference audio)
- **Datasets / metadata tables:** `ALL_condition_wo_SDD.json` (≈61 MB upstream training
  metadata), `song_describer-nosinging.csv` (Song Describer evaluation subset)

Users who need any of these should fetch the upstream repository at the pinned
revision above.

## Arrietty modifications

None beyond this notice and the trim recorded above.
