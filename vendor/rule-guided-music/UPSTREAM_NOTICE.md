# Rule-Guided Music upstream notice

This directory contains the runtime subset of Rule-Guided Music from
`https://github.com/yjhuangcd/rule-guided-music` at commit
`8ab4fa72aad202af16c3ddf676615e52d3d85c63`. The MIT License retained in
`LICENSE` covers the original Rule-Guided Music contributions. It does not
replace the component licenses listed below.

The subset contains the DiT, diffusion, piano-roll dataset, rule-guidance, and
VAE architecture code plus the released VAE configuration needed by the
Arrietty train and generation paths. Research results, notebooks, evaluation
tools, dataset-derived indexes, example images, experiment configurations,
compiled caches, and development-environment files are excluded.

Arrietty replaces the VAE module's dependency on the upstream training CLI
with a local equivalent configuration constructor. This avoids importing
unused experiment logging and trainer setup while preserving construction of
the published VAE architecture. The VAE YAML retains only the published model
architecture fields consumed by the runtime; upstream dataset and experiment
settings are excluded. Product integration, checkpoint validation, LoRA
training, adapter serialization, and output handling live outside this directory.

## Included third-party components

The runtime subset retains code derived from the following pinned upstream
components. Their complete license texts are stored under `LICENSES/`.

- `guided_diffusion/dit.py` contains substantial material from Meta's DiT
  [`models.py`](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py)
  at `ed81ce2229091fd4ecc9a223645f95cf379d582b`, modified upstream
  for the Rule-Guided Music model. The retained Meta copyright header and
  `LICENSES/facebookresearch-DiT-CC-BY-NC-4.0.txt` apply. This component is
  restricted to non-commercial use under CC BY-NC 4.0.
- `guided_diffusion/logger.py` is based on OpenAI Baselines `logger.py` at
  `ea25b9e8b234e6ee1bca43083f8f3cf974143998`; see
  `LICENSES/openai-baselines-MIT.txt`.
- `guided_diffusion/unet.py`, `guided_diffusion/nn.py`,
  `guided_diffusion/gaussian_diffusion.py`, `guided_diffusion/fp16_util.py`,
  `guided_diffusion/losses.py`, `guided_diffusion/respace.py`,
  `guided_diffusion/script_util.py`, and `guided_diffusion/dist_util.py`
  contain material from OpenAI
  Guided Diffusion at `22e0df8183507e13a7813f8d38d51b072ca1e67c`; see
  `LICENSES/openai-guided-diffusion-MIT.txt`.
- `taming/modules/diffusionmodules/model.py` matches the CompVis
  Taming Transformers implementation at
  `3ba01b241669f5ade541ce990f7650a3b8f65318`; see
  `LICENSES/CompVis-taming-transformers-MIT.txt`.
- `taming/modules/distributions/distributions.py` matches the CompVis Latent
  Diffusion implementation at `a506df5756472e2ebaf9078affdde2c4f1502cd4`;
  see `LICENSES/CompVis-latent-diffusion-MIT.txt`. The same pinned source
  also contains matching material in `ldm/lr_scheduler.py` and
  `ldm/models/autoencoder.py`, retained with modifications in
  `taming/lr_scheduler.py` and `taming/models/klvae_pedal.py`, respectively.

These mappings record the reviewed matching sources and license obligations;
they do not claim that each comparison revision is the exact historical
ancestor of every local modification.

Released model files are downloaded separately from
`yjhuangcd/rule-guided-music` at immutable Hugging Face revision
`e2e1e2530adffc016cb9c047f00cb49282b276a3`. They are not included in this
source subset. The repository metadata declares the model release MIT. That
metadata does not remove the CC BY-NC 4.0 restriction on the included
DiT-derived source component, and it is not a substitute for artifact-specific
license review before redistribution.

The pinned upstream `datasets/README.md` states that the released diffusion
model was trained on MAESTRO, Muscore, and a Pop class assembled from Pop1k7
and POP909. Arrietty does not redistribute those datasets. Their terms are
separate from the checkpoint repository's MIT metadata; in particular, the
upstream documentation describes Muscore as crawled from its website but does
not provide a dataset license or redistribution grant. Dataset sources and the
model paper are linked from the upstream README at the revision above.

The [MAESTRO provider](https://magenta.tensorflow.org/datasets/maestro)
specifies CC BY-NC-SA 4.0 for that dataset. The
[POP909 repository LICENSE](https://github.com/music-x-lab/POP909-Dataset/blob/master/LICENSE)
uses MIT terms referring to software and associated documentation; its
[dataset README](https://github.com/music-x-lab/POP909-Dataset)
requests citation without separately specifying terms for the dataset contents.
These statements do not establish redistribution rights for all training data.
