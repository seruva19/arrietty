# AnyAccomp — upstream notice

Source: https://github.com/AmphionTeam/AnyAccomp at commit
`82604b5e3107944ad4c49fc64900b86118ae2c62` (MIT; see `LICENSE`). The associated
paper is Zhang et al., “AnyAccomp: Generalizable Accompaniment Generation via
Quantized Melodic Bottleneck,” arXiv:2509.14052.

Released weights come from https://huggingface.co/amphion/anyaccomp at revision
`9aa9e62427337bf1df4caa3c4f3e6ad934522e71`. The model card identifies them as
CC BY 4.0, which requires attribution. Asset names, sizes, and SHA-256 digests
are pinned in `src/arrietty/assets/anyaccomp.py`.

This directory contains an unmodified subset of the flow-matching model,
chromagram VQ-VAE, vocoder, mel processing code, and configurations. The
upstream `llama_nar.py` targets an older Transformers API; Arrietty provides a
checkpoint-compatible runtime in `src/arrietty/training/anyaccomp_runtime.py`.
The vendored modules are activated under their upstream package names only
within the backend import context.

The paper's MERT teacher is not a runtime dependency. No upstream training code
was released; Arrietty supplies its own data, loss, training, and inference
integration around the vendored model definitions.
