# Llambada — vendored source

Upstream code: https://github.com/CremiAI/LLambada
Pinned revision: `34675ca36747f914c64acc9f0394a7a3d0d965f8`
Weights: https://huggingface.co/songgen/Llambada at `32f2e3e681da9353ae5bddd25722289b77929594`

## Terms

* **Llambada** declares Apache-2.0 in the "License" section of its README. The repository
  ships no LICENSE file; the declaration is the README text at the pinned revision.
* `models/base/cond_transformers/` derives from lucidrains' audiolm-pytorch (MIT) by way of
  open-musiclm (MIT); both licence texts are kept as `LICENSE-audiolm-pytorch` and
  `LICENSE-open-musiclm`.
* `models/base/tokenizers/laion_clap/` is a copy of LAION-CLAP (CC0-1.0), kept as
  `LICENSE-laion-clap`; its model-config JSON files and BPE vocabulary are included.
* The models it runs carry their own terms: MERT-v0 is CC-BY-NC-4.0, which makes any
  Llambada run non-commercial regardless of the Apache-2.0 on the code and weights.

## What is carried

Only the 35 Python files reachable from `models/Llambada/builder.py` and
`models/Llambada/llambada.py` (6,797 lines), the CLAP model configs and the BPE vocabulary -
56 files. Trainers, demos, data loaders, notebooks, the Gradio stub and the `encoders/`
wrapper are not vendored; Arrietty's backend provides its own data and training code.

## Two import hazards, recorded here because they fail silently

* **Directory casing.** The CLAP package directory is `clap_module/` (lowercase). This spelling is required on
  case-sensitive filesystems; `CLAP_Module` is the exported class name.
* **Top-level module names.** `laion_clap/__init__.py` appends its own directory to
  `sys.path` and imports the top-level names `hook` and `clap_module`. The pip `laion_clap`
  package does the same with the same names, so whichever is imported first owns them in
  `sys.modules`. Arrietty imports this tree inside a context that removes and restores those
  names, and asserts that `clap_module` resolves under this directory.

* **`torch.load` defaults.** `clap_module/factory.py` loads the CLAP checkpoint with a bare
  `torch.load`, which on torch >= 2.6 means `weights_only=True`; the checkpoint stores numpy
  scalars beside its tensors, so the load fails. Arrietty does not switch to
  `weights_only=False`: while the CLAP model is built, and for that one pinned path only, it adds
  numpy's scalar reconstructor and dtype classes to the allow-list. Every other file still loads
  strictly.

## One file added from the weights repository

`models/base/tokenizers/laion_clap/clap_module/bpe_simple_vocab_16e6.txt.gz` is not in the
code repository's git tree - the upstream tokenizer loads it from that directory at import,
and the file is only published at the root of `songgen/Llambada` (revision
`32f2e3e681da9353ae5bddd25722289b77929594`, 1,356,917 bytes, sha256
`924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a`). It is OpenAI CLIP's
BPE merge table, distributed under CLIP's MIT licence, as LAION-CLAP also ships it. A copy
built from git alone cannot import without this file.

## EnCodec: the Transformers port instead of the `encodec` package's checkpoint

Upstream builds its acoustic tokenizer with `EncodecModel.encodec_model_24khz()` from the
`encodec` package, which downloads `encodec_24khz-d7cc33bc.th` from dl.fbaipublicfiles.com
through torch.hub. The original checkpoint is not provisioned by this backend.

Arrietty therefore runs the official Transformers port, `facebook/encodec_24khz` at revision
`c1dbe2ae3f1de713481a3b3e7c47f357092ee040` (`model.safetensors`, 93,119,608 bytes, sha256
`37a7cb100f71a29e6c1d815aca8666a1d7ea8885ebe44c306c751a5103559d57`), behind a wrapper with the
same interface as `models/base/tokenizers/encodec_wrapper.py`: 24 kHz, 6 kbps (8 of 32
quantizers), codes as (batch, time, quantizers). The vendored wrapper is unchanged and still
imported, so the `encodec` package remains a dependency; only its checkpoint is not used.

The wrapper preserves upstream's 24 kHz, 6 kbps, eight-quantizer interface.

Terms: the EnCodec repository's LICENSE is MIT, and its README states that the code is released
under it; neither the README nor the port's model card states separate terms for the weights.

## Arrietty modifications

The retained CLAP manifest helper requires an explicit local dataset root instead
of rewriting entries to an upstream mount. Remote manifest handling is unchanged.

Prose-only modifications also apply to `models/base/tokenizers/laion_clap/clap_module/utils.py`; runtime behavior is unchanged.

`models/base/tokenizers/laion_clap/clap_module/utils.py` omits inactive loader and log-parsing comments; active behavior is unchanged.

`models/base/cond_transformers/transformers.py` describes query/key normalization directly
and retains its public paper reference; executable code is unchanged by the comment edit.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `models/base/tokenizers/laion_clap/clap_module/timm_model.py`.
