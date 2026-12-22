# Upstream notice — SongBloom

- **Upstream project:** SongBloom (author "CypressYang").
  The upstream README ships **no `git clone` URL**. The published artefacts it
  links to are the model card https://huggingface.co/CypressYang/SongBloom and
  the demo page https://cypress-yang.github.io/SongBloom_demo. A GitHub source
  URL could not be confirmed from the README and has NOT been guessed here.
- **License:** custom "License Terms of SongBloom" (see `LICENSE` in this
  directory) — Copyright (C) 2025 Tencent.
- **Snapshot date:** 2026-07-06

This directory is a static snapshot of the upstream project's source code. All
code here is the property of its original authors (Tencent / CypressYang) and is
included in this repository purely for convenience, so that the arrietty
training backend works without a separate clone step.

> **License caveat (review before public/commercial use).** The SongBloom
> license grants the right to copy, modify, publish, distribute and sublicense
> the software, **but restricts usage to academic purposes only** and explicitly
> forbids "any commercial or production purposes under any circumstances."
> Redistribution of the source is permitted; commercial/production use is not.

This package subset also contains code adapted from NVIDIA BigVGAN and copied
from x-transformers. Their MIT license texts are preserved under `LICENSES/` as
the corresponding source headers require.

The separately provided legacy NLTK averaged-perceptron model has SHA-256
`25a5a19c7ced7b2bac3831da5bc0afcc2c34e5dd01cd4f361bb799949a696238`.
Arrietty verifies that digest, loads its primitive `(weights, tagdict, classes)`
tuple with a restricted unpickler that permits only the required `set`
constructor, validates the schema, and attaches it to
`PerceptronTagger(load=False)`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `models/musicldm/inference/sampling.py`.
