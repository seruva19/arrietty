# Upstream notice — OpenMusic (QA-MDT)

## Snapshot provenance

- **Upstream repository:** https://github.com/ivcylc/OpenMusic
- **Pinned revision:**
  [`ceebbdbee6961be7b6402529e437122c240fdef1`](https://github.com/ivcylc/OpenMusic/commit/ceebbdbee6961be7b6402529e437122c240fdef1)
  — the same revision recorded in `src/arrietty/assets/vendor.py`
  (`VENDOR_SOURCES["openmusic"]`).
- **Recorded local snapshot date:** 2026-09-05
- **Primary license:** MIT License, Copyright (c) 2024 Chang Li; see
  [`LICENSE.md`](LICENSE.md).

## Embedded third-party code and license copies

The upstream tree copies or adapts third-party code. The root MIT license does
not replace those components' own terms; the original copyright and source
headers have been retained in every kept file.

| Component | Copied or adapted locations | License situation |
| --- | --- | --- |
| HiFi-GAN (jik876) | `audioldm_train/modules/hifigan/` | MIT, verbatim copy retained at [`audioldm_train/modules/hifigan/LICENSE`](audioldm_train/modules/hifigan/LICENSE). |
| Meta MAE / AudioMAE | `audioldm_train/modules/audiomae/` | Files carry the Meta Platforms header pointing at "the LICENSE file in the root directory of this source tree"; upstream ships no such per-component file, only the root MIT `LICENSE.md`. |
| Meta DiT / PixArt lineage | `audioldm_train/modules/diffusionmodules/PixArt.py`, `PixArt_blocks.py` | Same Meta header and same missing per-component license file as above. |
| LAION CLAP / OpenAI CLIP | `audioldm_train/modules/clap/` | Adapted from CLIP (MIT, Copyright (c) 2021 OpenAI) per the file headers; no separate license file upstream. |
| Naver cuRoPE2D | `audioldm_train/modules/diffusionmodules/utils_pos_embedding/curope/` | Header declares **CC BY-NC-SA 4.0, non-commercial use only**. See "Remaining licensing uncertainty" below. |
| x-transformers, DPM-Solver, Stable Diffusion latent-diffusion modules | `audioldm_train/modules/diffusionmodules/x_transformer.py`, `audioldm_train/modules/latent_diffusion/` | Attributed in file headers/docstrings; no separate license files upstream. |

No license, notice or copying file was removed by the trim.

## Retained from upstream

| Retained path | Why |
| --- | --- |
| `audioldm_train/` | The only package Arrietty imports. The vendor root is inserted on `sys.path` by `openmusic_import_context()` and `audioldm_train.utilities.model_util.instantiate_from_config` is imported from it; the model graph is then built from dotted targets inside this package (`modules.latent_diffusion.ddpm.LatentDiffusion`, `modules.latent_encoder.autoencoder.AutoencoderKL`, `modules.diffusionmodules.PixArt.PixArt_MDT_MOS_AS_TOKEN`, `conditional_models.FlanT5HiddenState`, `losses.LPIPSWithDiscriminator`). Kept whole, because upstream modules import their own siblings lazily. |
| `audioldm_train/__init__.py` | Vendor-contract presence marker (`VENDOR_CONTRACTS["openmusic"]`). |
| `audioldm_train/modules/latent_diffusion/ddpm.py` | Explicit existence check in `prepare_openmusic_source()`. |
| `audioldm_train/config/mos_as_token/qa_mdt.yaml` | Read directly by `openmusic_model_config()` to build the QA-MDT model config. |
| `audioldm_train/modules/clap/open_clip/model_configs/*.json`, `bpe_simple_vocab_16e6.txt.gz`, `audioldm_train/modules/clap/training/audioset_textmap.npy` | Data files opened at runtime by the retained CLAP code (model configs, BPE tokenizer vocabulary, class-name map). |
| `audioldm_train/modules/diffusionmodules/utils_pos_embedding/curope/{curope.cpp,kernels.cu,setup.py}` | Sources of the optional CUDA RoPE extension referenced by the retained `curope2d.py`. |
| `offset_pretrained_checkpoints.json` | Rewritten in place at runtime by `openmusic_import_context()` to point the upstream loader at Arrietty's checkpoint directory, then restored. |
| `requirements.txt`, `qamdt.yml` | Document the upstream dependency set (pip pins and the conda environment) that Arrietty's extras are derived from. |
| `LICENSE.md`, `audioldm_train/modules/hifigan/LICENSE` | Legally required. |

## Trimmed from this snapshot

The paths below exist upstream at the pinned revision but are NOT part of this
snapshot. No Arrietty code path references any of them. Users who need them
should fetch the upstream repository at the pinned revision above.

| Trimmed path | Group | Why |
| --- | --- | --- |
| `readme.md` | Docs | Upstream project readme. |
| `audioldm_train/modules/audiomae/README.md` | Docs | AudioMAE component readme. |
| `gradio/gradio_app.py`, `gradio/requirements.txt` | Demo app | Upstream Gradio demo and its own dependency pins; Arrietty never launches it. |
| `infer/infer.sh`, `infer/infer_mos1.py` … `infer/infer_mos5.py` | Demo / CLI | Standalone upstream inference drivers. Arrietty builds and samples the model itself through `src/arrietty/training/openmusic_runtime.py`. |
| `test_prompts/good_prompts_1.lst`, `good_prompts_2.lst`, `good_prompts_3.lst`, `song_describer_dataset.lst` | Evaluation data | Prompt lists consumed only by the removed `infer/` scripts. |
| `run.sh` | Demo / launcher | Shell wrapper around upstream's own training entry point. |
| `audioldm_train/modules/audiomae/example.py` | Demo | AudioMAE usage example. |
| `**/__pycache__/` | Build residue | Compiled bytecode committed upstream (11 directories). |
| `**/.DS_Store` | Build residue | macOS Finder metadata. |

`audioldm_train/train/latent_diffusion.py` and `audioldm_train/train/autoencoder.py`
were **kept** despite being upstream entry points: they live inside the imported
package and are cheap to retain, and the trim rule prefers keeping Python
modules whose import status is uncertain.

No model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.onnx`)
were present in this tree; checkpoints are fetched at runtime by
`src/arrietty/assets/openmusic.py`.

## Remaining licensing uncertainty

`audioldm_train/modules/diffusionmodules/utils_pos_embedding/curope/curope2d.py`
carries a Naver Corporation header declaring **CC BY-NC-SA 4.0 (non-commercial
use only)**, which is incompatible with the root MIT declaration. The module is
reachable only through `utils_pos_embedding/pos_embed.py`; the import in
`PixArt.py` is commented out at this revision, so the default Arrietty code
path does not load it. It was kept rather than removed because upstream code
may import it lazily, but a commercial redistribution should confirm this
component's terms with upstream first.

Several copied Meta- and CLIP-derived files point at a root `LICENSE` file that
upstream does not ship. Their original copyright headers are intact here; the
underlying projects publish under CC-BY-NC (MAE), Apache-2.0/MIT (DiT, PixArt)
and MIT (CLIP), but upstream did not record which applies.

## Arrietty modifications

The vendored CLAP `open_clip/utils.py` no longer invokes `pip` from `save_p` when
the optional DeepDiff package is absent. It raises a conventional `ImportError`
instead, keeping dependency installation outside model execution. Arrietty's
OpenMusic training and generation paths do not call this serialization helper.
The retained CLAP data loader accepts `OPENMUSIC_WORKSPACE` as its workspace
root, and an inactive machine-specific import-path comment was removed.
Local CLAP webdatasets require the existing `--datasetpath` argument explicitly.
AudioMAE and audio-visual dataset inputs are caller-supplied paths, and obsolete
standalone debug harnesses with upstream machine paths were removed.

`audioldm_train/modules/clap/training/train.py` describes evaluation pair-matrix scaling
directly; the full similarity calculation and executable code are unchanged by these comment edits.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `audioldm_train/modules/diffusionmodules/PixArt.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `audioldm_train/modules/clap/open_clip/timm_model.py`, `audioldm_train/modules/diffusionmodules/attention.py`, `audioldm_train/modules/diffusionmodules/openaimodel.py`, `audioldm_train/modules/audiomae/sequence_gen/model.py`, `audioldm_train/modules/audiomae/sequence_gen/sequence_input.py`, `audioldm_train/modules/audiomae/util/patch_embed.py`, `audioldm_train/modules/latent_diffusion/ddpm.py`.
