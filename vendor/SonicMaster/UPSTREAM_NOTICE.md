# SonicMaster — vendored source

Upstream: https://github.com/AMAAI-Lab/SonicMaster
Pinned revision: `c4c0869c14bada6c5cb7d3decbcdc00e6a3050f5`

## Terms

The bundled upstream source is **Apache-2.0**; `LICENSE` is retained unmodified.
The released `AMAAI-Lab/SonicMaster` weights on Hugging Face carry the same
license in their card metadata.

The Oobleck VAE used for decoding comes from
`stabilityai/stable-audio-open-1.0` and is governed by the Stability AI
Community License. That repository is gated; `src/arrietty/assets/sonicmaster.py`
documents the fetched asset and its identity evidence.

## Retained files and behavior

- `model.py` retains `TangoFlux`, `DurationEmbedder`, and
  `StableAudioPositionalEmbedding`.
- `utils.py` retains `sample_linear_plus_uniform`, the timestep sampler used by
  `model.py`.
- `configs/tangoflux_config.yaml` retains the released model shape; Arrietty
  restates those constants in `src/arrietty/training/sonicmaster_runtime.py`.

Training interpolates from degraded latents to clean latents and predicts their
difference:

    interpolated = (1 - u) * deg_latents + u * latents
    target       = latents - deg_latents

Inference likewise starts from the encoded degraded input.

## Arrietty modifications

In `model.py`, rotary audio positions use the encoded latent frame count during
training and inference, allowing valid shorter encoded clips while preserving
the released 645-frame behavior, architecture, and checkpoint keys. Arrietty
also removes inactive commented inference and training alternatives and states
the current inference entry-point behavior neutrally; executable behavior is
unchanged.
