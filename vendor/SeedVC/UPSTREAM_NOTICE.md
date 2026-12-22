# Seed-VC — vendored source

Upstream: https://github.com/Plachtaa/seed-vc
Pinned revision: `51383efd921027683c89e5348211d93ff12ac2a8` (2025-04-20)

## Terms, and the consequence

**GPL-3.0**, for both the code and the released DiT weights. `LICENSE` is shipped
alongside this notice, unmodified.

This is the strongest copyleft of any tree vendored here, and stronger than the
AGPL/NC terms already accepted elsewhere in the catalogue, so the consequence is worth
stating plainly rather than leaving implicit:

* Arrietty's own code is **not** a derivative of this tree. Nothing under `src/` is
  GPL by virtue of this vendoring: the backend imports the vendored modules at runtime
  through `src/arrietty/training/seedvc_loader.py` and does not copy or modify them.
* **A LoRA adapter trained on these weights is a derivative of GPL-3.0 weights.**
  Distributing one carries GPL-3.0 obligations. Arrietty records this in the adapter
  metadata so the term travels with the artefact rather than being discovered later.
* Users must review these GPL-3.0 distribution obligations before distributing
  adapters trained on the released weights.

Nothing here restricts *use*; GPL-3.0 constrains distribution.

## What is here, and what is not

`modules/` and `configs/` - the model, the vocoder, the speaker encoder and the
released configurations - plus `LICENSE`. The Gradio applications, the training
scripts, the baselines and the evaluation harness are not included; Arrietty runs none
of them, and its trainer is written against the objective in upstream's `train.py`
rather than by invoking it.

`campplus_cn_common.bin` is **not** vendored. Upstream ships that 27 MB binary in the
repository root, but the same file is on the Hub as `funasr/campplus`, so it is
downloaded like every other asset instead of being committed.

## Which of the five configurations Arrietty uses, and why

`configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml`.

Four of the five released configurations use NVIDIA's BigVGAN as the vocoder, which
means `nvidia/bigvgan_*` and its custom remote code - a second code-loading path, and
optional CUDA extensions, inside an environment whose whole premise is one install.
The `xlsr_tiny` configuration uses the self-contained `hift.pt` vocoder instead.

## Runtime patches

The runtime source is unmodified. In `configs/config.json`, the reference-audio
path and input/output device selections are empty portable placeholders instead
of machine-specific defaults (modified 2026-11-05). Arrietty uses the preset named
above rather than this standalone configuration sample.

The only addition to the environment is `munch`, which upstream's `recursive_munch`
needs to turn the configuration dictionaries into attribute objects.
