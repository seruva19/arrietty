# Upstream notice — Aria

- Upstream: https://github.com/EleutherAI/aria
- Revision: `c2f67bc90b49335543c0249fe00fb84a9337faf8`
- License: Apache-2.0; the unmodified upstream license is preserved as `LICENSE`.
- Scope: the model architecture and PyTorch CUDA inference files used by the Arrietty backend. Training, evaluation, MLX, demo, configuration and example media are omitted.

The runtime files are copied from the pinned commit. Two imports were changed only to resolve within the `arrietty.vendors.aria` package instead of the upstream top-level `aria` package. Each changed file carries a header identifying the modification and pinned upstream revision:

- `inference/model_cuda.py`: `aria.model` became `..model`.
- `inference/sample_cuda.py`: `aria.inference` imports became package-relative imports.

| File | Upstream SHA-256 | Bundled SHA-256 |
| --- | --- | --- |
| `model.py` | `edc44bb1d73d20defe1b7cddc1203580b46c65177101ffc2dcca492a25e11055` | `edc44bb1d73d20defe1b7cddc1203580b46c65177101ffc2dcca492a25e11055` |
| `inference/__init__.py` | `67dea0f5b3ffcd4cd722f6b1ed5868b989e8d0b914c9417e4237a99679bcf355` | `67dea0f5b3ffcd4cd722f6b1ed5868b989e8d0b914c9417e4237a99679bcf355` |
| `inference/model_cuda.py` | `8e7e243c3d656d3e3a0c70e0dd6baf395bc0999f403a60c8b8096a10f1620ace` | `3202b61381ffaa363670e9b666ef304540fbf6c3fd3262fd4b761ddb7d56a67b` |
| `inference/sample_cuda.py` | `13239492348538978eb7a765d8abfe60441fb4a712af015a5ce53f4052f3d859` | `dd4b68b05287ea0fa67e071e13d4762b618bc9bd07494192ccb8942dd8be6be9` |
| `LICENSE` | `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6` | `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6` |
