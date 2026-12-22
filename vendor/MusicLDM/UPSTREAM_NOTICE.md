# MusicLDM — vendored upstream snapshot

- **Upstream project:** MusicLDM
- **Upstream URL:** https://github.com/RetroCirce/MusicLDM
- **Pinned revision:** `c8100b562b94e0928a676f5cb81b087fded11422`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["musicldm"]`)
- **Snapshot date:** 2026-09-05
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
  (CC BY-NC-SA 4.0), retained at `LICENSE`.
  Embedded third-party license copy: `interface/src/hifigan/LICENSE` (MIT, HiFi-GAN,
  Copyright (c) 2020 Jungil Kong).

## How Arrietty uses this tree

Arrietty's `musicldm` backend runs inference and clean-room LoRA training through the
Diffusers `MusicLDMPipeline` (`src/arrietty/training/musicldm_runtime.py`,
`src/arrietty/training/musicldm.py`) against the `ircam-reach/musicldm` checkpoint
(`src/arrietty/assets/musicldm.py`). This checkout is the **reference implementation** that
the backend's design follows and that users may read or modify:

- `src/arrietty/vendor_contracts.py` and `scripts/fetch_vendor_assets.py` use
  **`interface/musicldm.yaml` as the presence marker** for this vendor tree; the graph node
  `model_musicldm` exposes the checkout path as the required `vendor_repo` field
  (`src/arrietty/configs/musicldm.py` rejects a run without it).
- Arrietty does not place this tree on `sys.path` or import its modules. The Python
  packages under `interface/src/` remain complete because upstream packages import
  their own submodules lazily; removing them would break source-directed use of the
  vendored reference tree.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE` | Required license text (CC BY-NC-SA 4.0). |
| `interface/musicldm.yaml` | Presence marker used by `vendor_contracts.py` / `fetch_vendor_assets.py`; upstream model + data configuration. |
| `interface/config_16k_64.json` | Vocoder/mel configuration read by the upstream inference path. |
| `interface/infer_musicldm.py`, `interface/generate_script.sh`, `interface/sample_file.txt` | Upstream inference entry point and the prompt list / launcher it reads. |
| `interface/src/clap/` | CLAP text/audio encoder package, including `clap_module/model_configs/*.json`, `clap_module/bpe_simple_vocab_16e6.txt.gz` (tokenizer vocab) and `training/audioset_textmap.npy` (label map) that the code loads at runtime. |
| `interface/src/hifigan/` | Vocoder package plus its `config_16k_64.json` and its MIT `LICENSE`. |
| `interface/src/latent_diffusion/`, `interface/src/latent_encoder/`, `interface/src/utilities/` | Diffusion model, VAE/wave decoder, and audio/STFT/dataset utilities — the reference implementation of the pipeline Arrietty reproduces. |
| `musicldm_environment.yml` | Upstream dependency declaration (documents the dependency set). |
| `.gitignore` | Kept so a modified working checkout stays clean. |

## Trimmed from this snapshot

- **Docs and media:** `README.md`, `musicldm-hf.png` (project logo/screenshot).
- **Model weights:** `interface/taming/modules/autoencoder/lpips/vgg.pth` — a stray LPIPS
  weight file; `*.pth` is gitignored repo-wide and nothing in the retained code loads it.
  The now-empty `interface/taming/` directory was removed with it.

Users who need any of the removed material should fetch the upstream repository at the
pinned revision above.

## Arrietty modifications

The vendored CLAP `clap_module/utils.py` no longer invokes `pip` from `save_p`
when the optional DeepDiff package is absent. It raises a conventional
`ImportError` instead, keeping dependency installation outside model execution.
Arrietty's MusicLDM training and generation paths do not call this serialization
helper.

Generated-audio, CLAP checkpoint, sample-audio, and workspace locations use
portable defaults and may be set with `MUSICLDM_GENERATED_DIR`,
`MUSICLDM_CLAP_CHECKPOINT`, `MUSICLDM_CLAP_AUDIO`, and `MUSICLDM_WORKSPACE`.
CLAP local-webdataset preparation also requires the existing `--datasetpath`
argument explicitly and resolves local manifest entries beneath that root.

`interface/src/clap/training/train.py` describes evaluation pair-matrix scaling directly;
the full similarity calculation and executable code are unchanged by these comment edits.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `interface/src/clap/clap_module/timm_model.py`, `interface/src/latent_diffusion/modules/attention.py`, `interface/src/latent_diffusion/modules/diffusionmodules/openaimodel.py`.
