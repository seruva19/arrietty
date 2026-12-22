# Upstream notice — DiffRhythm2

## Snapshot provenance

- **Upstream repository:** https://github.com/xiaomi-research/diffrhythm2
- **Base revision:**
  [`13a7b091f45124f611e36ee674973234f38d55b6`](https://github.com/xiaomi-research/diffrhythm2/commit/13a7b091f45124f611e36ee674973234f38d55b6)
  (2025-11-06)
- **Snapshot date:** 2026-09-05
- **Primary license:** Apache License 2.0, Copyright 2025 ASLP Lab and
  Xiaomi Inc.; see [`LICENSE`](LICENSE).

The base revision identifies the upstream source snapshot. The redistributed
tree omits the paths listed under "Trimmed from this snapshot" and contains the
following local compatibility changes:

- `bigvgan/model.py` directly decodes inputs no longer than one chunk.
- `diffrhythm2/backbones/llama_attention.py` has compatibility imports and
  defaults for newer Transformers releases.
- `diffrhythm2/cache_utils.py` supports both Transformers 4 and 5 cache
  constructors.
- `g2p/g2p/mandarin.py` initializes the Chinese polyphone predictor on first
  Chinese conversion and accepts the verified external ONNX path.
- `g2p/g2p/chinese_model_g2p.py` accepts a separate ONNX path while continuing
  to load the tokenizer configuration and dictionaries from this source tree.
- `g2p/language_segmentation/LangSegment.py` accepts the legacy and current
  py3langid model-loader APIs while preserving `MODEL_FILE` and normalized
  probability scoring.

This notice and the license files listed below are Arrietty additions. The
runtime adapter remains outside the snapshot under `src/arrietty`.

## Embedded third-party code and license copies

The upstream DiffRhythm2 repository contains copied or adapted third-party
code. Its root Apache license does not replace those components' file-specific
terms. Copyright and source notices in the copied files have been retained.

| Component | Copied or adapted locations | License copy | Authoritative provenance |
| --- | --- | --- | --- |
| NVIDIA BigVGAN | NVIDIA-authored portions of `bigvgan/**` | MIT for the Python and CUDA loader files: [`bigvgan/LICENSE`](bigvgan/LICENSE); Apache-2.0 for the header-marked CUDA C/C++ files: [`LICENSE_3`](bigvgan/incl_licenses/LICENSE_3) | [BigVGAN v2.4, `7d2b454564a6c7d014227f635b7423881f14bdac`](https://github.com/NVIDIA/BigVGAN/tree/7d2b454564a6c7d014227f635b7423881f14bdac) |
| HiFi-GAN | `bigvgan/model.py`, `bigvgan/env.py`, `bigvgan/utils.py` | MIT: [`LICENSE_1`](bigvgan/incl_licenses/LICENSE_1) | [jik876/hifi-gan, `4769534d45265d52a904b850da5a622601885777`](https://github.com/jik876/hifi-gan/tree/4769534d45265d52a904b850da5a622601885777) |
| Snake activation | `bigvgan/activations.py` | MIT: [`LICENSE_2`](bigvgan/incl_licenses/LICENSE_2) | [EdwardDixon/snake, `90343ed9458364dc3e622fc37be49d35afc26a6b`](https://github.com/EdwardDixon/snake/tree/90343ed9458364dc3e622fc37be49d35afc26a6b) |
| alias-free-torch | `bigvgan/alias_free_activation/torch/**` | Apache-2.0: [`LICENSE_3`](bigvgan/incl_licenses/LICENSE_3) | [junjun3518/alias-free-torch, `390ccc265a4087b78cf1ee9098d48721d848fdc5`](https://github.com/junjun3518/alias-free-torch/tree/390ccc265a4087b78cf1ee9098d48721d848fdc5) |
| Julius | portions of `bigvgan/alias_free_activation/torch/filter.py` | MIT: [`LICENSE_5`](bigvgan/incl_licenses/LICENSE_5) | [adefossez/julius, `2ff87901b0841a533053a5c34d0fa43486764086`](https://github.com/adefossez/julius/tree/2ff87901b0841a533053a5c34d0fa43486764086) |
| Amphion MaskGCT G2P | `g2p/**`, except the separately identified files below | MIT: [`g2p/LICENSE`](g2p/LICENSE) | [open-mmlab/Amphion, `26f6883110181f1dbfe95c70a7c7dbaf4de5f42a`](https://github.com/open-mmlab/Amphion/tree/26f6883110181f1dbfe95c70a7c7dbaf4de5f42a/models/tts/maskgct/g2p) |
| py3langid / LangSegment | `g2p/language_segmentation/LangSegment.py` | BSD-3-Clause: [`language_segmentation/LICENSE`](g2p/language_segmentation/LICENSE) | [adbar/py3langid, `3b99caf00d0dcbc9416a9d06f8e5b690e919a74e`](https://github.com/adbar/py3langid/tree/3b99caf00d0dcbc9416a9d06f8e5b690e919a74e) |
| PaddlePaddle number normalization, via GPT-SoVITS | `g2p/language_segmentation/utils/num.py` | Apache-2.0: [`LICENSE`](LICENSE) | [GPT-SoVITS source carrying the PaddlePaddle header, `48b1a0169a28582a8984402f82cf438d3bfa6aca`](https://github.com/RVC-Boss/GPT-SoVITS/blob/48b1a0169a28582a8984402f82cf438d3bfa6aca/GPT_SoVITS/text/zh_normalization/num.py) |
| Hugging Face Transformers | `diffrhythm2/backbones/flex_attention.py` and adapted Llama/cache implementations under `diffrhythm2/` | Apache-2.0: [`LICENSE`](LICENSE) | [closest flex-attention lineage, `e032d12e8a402d3ec1ab7ec26b92d917f447af29`](https://github.com/huggingface/transformers/blob/e032d12e8a402d3ec1ab7ec26b92d917f447af29/src/transformers/integrations/flex_attention.py); [required v4.47.1 release, `241c04d36867259cdf11dbb4e9d9a60f9cb65ebc`](https://github.com/huggingface/transformers/tree/241c04d36867259cdf11dbb4e9d9a60f9cb65ebc) |

The numbered filenames and component mapping follow NVIDIA's v2.4
`incl_licenses` bundle, but only components present here are included. License
wording is copied verbatim from each pinned primary repository; terminal-newline
normalization does not alter the terms.

## External model asset

`g2p/sources/g2p_chinese_model/poly_bert_model.onnx` (76,583,333 bytes) is
git-ignored and is not tracked in this repository. A local ignored copy may be
present for runtime use, but a clean release archive must not include it. The
expected LFS object has SHA-256
`8765d835ffdf9811c832d4dc7b6a552757aa8615c01d1184db716a50c20aebbc`.
The exact object is available from the authors' DiffRhythm repository at
[`28ad63c0f096fe2ee258bcabbcf081d5d9366afd`](https://github.com/ASLP-lab/DiffRhythm/blob/28ad63c0f096fe2ee258bcabbcf081d5d9366afd/g2p/sources/g2p_chinese_model/poly_bert_model.onnx).
That repository includes the Apache-2.0 license, but does not separately state
the model's training-data terms. Arrietty downloads the object into the managed
checkpoint directory and verifies its size and SHA-256 before the G2P runtime
can parse it. The configuration, vocabulary, and dictionaries remain the files
from this pinned DiffRhythm2 source tree.

## Retained from upstream

| Retained path | Why |
| --- | --- |
| `inference.py` | Vendor-contract presence marker (`VENDOR_CONTRACTS["diffrhythm2"]`) and the upstream reference entry point. |
| `diffrhythm2/` | Imported by Arrietty: `diffrhythm2.cfm.CFM`, `diffrhythm2.backbones.dit.DiT`, `diffrhythm2.cache_utils.BlockFlowMatchingCache`. Whole package kept because it imports its own submodules. |
| `bigvgan/` | Imported by Arrietty as `bigvgan.model.Generator` (vocoder). Includes the CUDA extension sources under `alias_free_activation/cuda/`, which `load.py` JIT-compiles at runtime. |
| `g2p/` | Imported as `g2p.g2p_generation.chn_eng_g2p` by the Arrietty lyric tokenizer, which also reads `g2p/g2p/vocab.json` directly. The tables under `g2p/sources/` and `g2p/utils/*.json` are opened at runtime by the phonemizer. |
| `requirements.txt` | Documents the upstream dependency set cited by Arrietty's extras. |
| `LICENSE`, `bigvgan/LICENSE`, `bigvgan/incl_licenses/`, `g2p/LICENSE`, `g2p/language_segmentation/LICENSE` | Legally required; see the table above. |
| `.gitignore` | Upstream ignore rules for `ckpt`/`results`/`__pycache__` inside this tree. |

`g2p/sources/g2p_chinese_model/poly_bert_model.onnx` is git-ignored and not part
of the tracked snapshot, but a locally fetched copy is left in place when
present because the Chinese g2p path loads it at runtime (see
`scripts/fetch_vendor_assets.py`).

## Trimmed from this snapshot

The paths below exist upstream but are NOT part of this snapshot. No Arrietty
code path references any of them. Users who need them should fetch the upstream
repository at the pinned revision above.

| Trimmed path | Group | Why |
| --- | --- | --- |
| `README.md` | Docs | Upstream project readme. |
| `src/diffrhythm2_logo.png`, `src/model1.png`, `src/model2.png` | Media | Logo and architecture diagrams used only by the readme. |
| `example/lrc/1.lrc`, `example/prompt/2.wav`, `example/test.jsonl` | Demo data | Sample lyrics, prompt audio and demo manifest for the upstream demo run. |
| `inference.sh` | Demo | Shell wrapper that runs `inference.py` over the removed `example/test.jsonl`. |
| `**/__pycache__/` | Build residue | Compiled bytecode. |

## Remaining provenance uncertainty

The source comment in `LangSegment.py` names
`https://github.com/juntaosun/LangSegment`, which is no longer accessible. The
file itself carries the py3langid copyright preamble and points to py3langid's
license; the published `LangSegment` 0.2.0 package also declares BSD. The BSD
text included here is the exact license from the named primary py3langid
repository. The precise LangSegment fork revision is unknown.

The exact Transformers fork point is likewise unknown. The closest identified
official lineage for `flex_attention.py` is commit
`e032d12e8a402d3ec1ab7ec26b92d917f447af29` (2025-04-09), but the files are not
byte-identical; the snapshot itself requires Transformers v4.47.1 for its Llama
APIs. Both source lines are Apache-2.0, and the Hugging Face copyright header
remains on `flex_attention.py`.

## Arrietty modifications

None beyond this notice and the trim recorded above, except the compatibility
patches listed under "Snapshot provenance".

Prose-only modifications also apply to `g2p/language_segmentation/LangSegment.py`, `g2p/g2p/chinese_model_g2p.py`, and `g2p/g2p/mandarin.py`; runtime behavior is unchanged.

The retained language-segmentation and Chinese G2P helpers omit inactive alternative imports and processing statements; active behavior is unchanged.
