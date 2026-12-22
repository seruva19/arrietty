# M2UGen (MuMu-LLaMA) - upstream notice

Reference copies of the authors' code, unmodified. Nothing here is imported: `arrietty.training.m2ugen_runtime` restates
the model, because upstream's `llama/llama.py` and `llama/tokenizer.py` carry a GPL-3 header ("This software may be used
and distributed according to the terms of the GNU General Public License version 3") and are neither vendored nor used.

* Code: `shansongliu/MuMu-LLaMA` (the `M2UGen` repository redirects here) at commit
  `7bfc179380acc34f9434bce7e0153f118a8ab10e`, MIT (`LICENSE`, Copyright (c) 2023 Atin Sakkeer Hussain).
* The demo Space `M2UGen/M2UGen-Demo` at revision `e7323f2043533e2e05c419a9510e5b4d632fd973` (card licence tag `mit`).
  Its `llama/m2ugen.py` is the model code that matches the release checkpoint; GitHub's later `mumu_llama.py` pools MERT
  and ViViT features through an RNN and attention (`mu_mert_rnn`, `iu_vivit_rnn`, ...) that the checkpoint has no weights for.
* Weights: `M2UGen/M2UGen-MusicGen-medium` at revision `921d5a39d87a0ca5444f13a92a963f9c5dd829e2`, `checkpoint.pth`,
  30,637,911,016 bytes, sha256 `e67e91cb60047cd4165ad9a29e19529b8fce112f78a814d1f7677855319385ad` (see `arrietty.assets.m2ugen`).

| File | sha256 (LF) | Source |
| --- | --- | --- |
| `LICENSE` | `f05951b06c9940ecdecb9c2a6937e8df9744288a684b3603fb4b72b7306b2a46` | GitHub `LICENSE` |
| `space/llama/m2ugen.py` | `9db8ed0686ad54c3b93c82c4fe8eb0c28ccde562ae8c11039894a07612277989` | Space `llama/m2ugen.py` |
| `space/llama/projector.py` | `079c6300aa6c862bd567a503bc6cdbedcb1f36b66dd3ab9486369d7775a568de` | Space `llama/projector.py` (identical on GitHub) |
| `space/llama/utils.py` | `f97e6f2bdc31f03766491ebb429031f9a7771ca2107a48ae4d9acef9ad266ecc` | Space `llama/utils.py` (identical on GitHub) |
| `space/app.py` | `61943ab7ec4e509a81d4856d3e577eff3f1be4241f097c3b21b6a24fe77ad9a0` | Space `app.py` (loading and sampling defaults) |
| `github/MuMu-LLaMA/llama/mumu_llama.py` | `d17ae7fd997944cc92024ee1bdd28656ceb3975039b8a2a0381b960ba356573b` | GitHub, for the divergence above |
| `github/MuMu-LLaMA/data/instruction_datasets.py` | `6c06cf6285c8e01b28521f7e58b859fc51952f6f1216961704cd6d4673ae24cd` | GitHub (example layout) |
| `github/MuMu-LLaMA/data/dec_datasets.py` | `524b962f5d49485fc37d8c925ccbfb512345c519bfaff952262a332d8952fb11` | GitHub (text-to-music layout) |
| `github/MuMu-LLaMA/engine_train.py` | `0970e761d37de0f036dc293f620e14135be21edd980783cb44ae7249c492525e` | GitHub (loss = c_loss + mse) |
| `github/MuMu-LLaMA/main_train.py` | `925462a92fa1ac4a0cc9a74450768737507520b7a0027be8fb1fd084931f8486` | GitHub (optimiser, betas 0.9 / 0.95) |
| `incl_licenses/LLAMA2_LICENSE.txt` | `8c17c2ebb0ea011be9981cc3922db8ca8fa61e828c5d3f44cb6ae342bf80460b` | Llama 2 Community License, from `NousResearch/Llama-2-7b-hf@8efe6c9b93655b934e27bd9981e3ec13e55aee9d` |
| `incl_licenses/LLAMA2_USE_POLICY.md` | `7c23fb36d80141c4ab8cdbb61ee4790102ebd2bf7aeff414453177d4f2110e5d` | Llama 2 Acceptable Use Policy, same source |

## Terms, per component

| Component | Where it comes from | Terms |
| --- | --- | --- |
| M2UGen code | GitHub / Space | MIT, except `llama/llama.py` and `llama/tokenizer.py` (GPL-3 header; not vendored) |
| LLaMA-2 7B weights (with upstream's adapters) | inside `checkpoint.pth` | Llama 2 Community License and Acceptable Use Policy (the card's `mit` tag cannot relicense them). Ungated in this repository; not fetched from Meta's gated repository |
| LLaMA-2 tokenizer | Space `ckpts/LLaMA-2/tokenizer.model`, 499,723 bytes, sha256 `9e556afd...d347` (same blob as `NousResearch/Llama-2-7b-hf`) | Llama 2 Community License |
| MusicGen-medium | inside `checkpoint.pth` (frozen in every upstream stage); configs and T5 tokenizer from `facebook/musicgen-medium@d3bd7b00761b78ad7a8a05145ee31e7832e9916c` | CC BY-NC 4.0 - non-commercial |
| MERT-v1-330M | inside `checkpoint.pth`; not provisioned (music input cannot reach the LLM) | CC BY-NC 4.0 |
| ViT-B/16 (in21k), ViViT-B 16x2 | inside `checkpoint.pth`; not provisioned | Apache-2.0 / MIT |
| AudioLDM2 variant (`M2UGen/M2UGen-AudioLDM2`) | not used | AudioLDM2 weights CC BY-NC-SA 4.0 |
| MusicQA `EvalMusicQA.json` (documented text dataset) | `mu-llama/MusicQA@115b8056eaa9285c8518c63056fcabf6e7fa5138`, sha256 `d2fcb1f2623978d71b0cac99d856c7fe3d546bf8153b7e8e6a1d543ae437fc44` | card licence MIT; text only is read |

The authors' training datasets (`M2UGen/MUCaps`, `MUEdit`, `MUImage`, `MUVideo`) are gated and CC BY-NC-ND 4.0; none is used.
