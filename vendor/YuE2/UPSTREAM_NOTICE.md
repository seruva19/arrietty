# YuE2 runtime source

- Origin: https://github.com/multimodal-art-projection/YuE
- Revision: `92a73cc7652fcc1f937855e4b765e0a0edd7ff2e`
- Source license: Apache-2.0; see `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- Model weights: separately licensed CC BY-NC 4.0; see `MODEL_LICENSE`.

This snapshot retains `src/yue2`, package metadata, and license files. Upstream
examples, documentation, tests, assets, tools, and agent skills are omitted.
The runtime files are unmodified. Arrietty's differentiable training objectives,
dataset preparation, and adapters live in `src/arrietty/training/yue2*`.
No model weights or datasets are distributed in this snapshot. The optional community
real-audio tooling (token head, NAR companion, minted regularizer, MERT-v2-FullSong) is not
part of it; `src/arrietty/assets/yue2_realaudio.py` downloads it at pinned revisions.
