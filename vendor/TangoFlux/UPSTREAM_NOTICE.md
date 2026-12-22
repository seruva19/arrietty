# TangoFlux — vendored model code

Upstream: https://github.com/declare-lab/TangoFlux at `164420faa2b3f8a28bb013ccde7006422a616fc7`
Weights: https://huggingface.co/declare-lab/TangoFlux at `367005e963cb3a9fb2e03a46104d7de23e34ceea` and
https://huggingface.co/declare-lab/TangoFlux-base at `27037b18c2db98b5fea7dfa6fb72e66467c03926`

This Stability AI Model is licensed under the Stability AI Community License, Copyright © Stability AI Ltd. All Rights Reserved.
Powered by Stability AI.

## Terms

The repository publishes no separate code licence. Its `LICENSE.md` (kept here, with `Notice` and
`STABILITY_AI_COMMUNITY_LICENSE.md`) places the model under the Stability AI Community License for
non-commercial research use, requires the notice above, restricts WavCaps-derived data to academic use, and
invokes the UK data copyright exemption. Arrietty vendors the model file under those terms, with the documented local prose changes below, and
marks every TangoFlux run non-commercial.

## What is here

| File | sha256 |
| --- | --- |
| `tangoflux/model.py` | `0c7bd8110954118ffc2c059a0711f67fdbba6ed6a1e65d7978e488216170bdeb` |
| `LICENSE.md` | `a749038fe477e55b013dda8e8a17e42d94e46f27e92044b9a68fa8e658793f90` |
| `Notice` | `ca7b53e9b7892cbaddb079d744dfb039a35e1d0ced2117d5ba01a22412c2b88e` |
| `STABILITY_AI_COMMUNITY_LICENSE.md` | `624bc7855aed5cec432ababef34c9bb4cd496ac6609ef520aa7e0ca51ba76382` |

`model.py` holds the training objective (`TangoFlux.forward`) and the sampler (`inference_flow`); both are
used as they are. It imports only diffusers, transformers, datasets, numpy, tqdm and yaml.

## Checkpoint and runtime contract

1. **Checkpoint layout.** Both releases hold 684 float32 tensors: `transformer` 460, `text_encoder` 219,
   `duration_emebdder` 3 (upstream's spelling), `fc` 2. The T5 input embedding is absent because it is tied to
   `text_encoder.shared`; Arrietty allows exactly that one missing name and fails on anything else, where
   upstream loads with `strict=False`.
2. **The objective.** Logit-normal timesteps indexed into a 1000-step flow-match schedule,
   `noisy = (1 - sigma) * latents + sigma * noise`, target `noise - latents`, timestep divided by 1000. The
   shipped config has `uncondition: false`: no caption dropout in training.
3. **What upstream optimises.** `transformer` and `fc` only; the duration embedder never reaches the optimiser.
4. **Clips.** `read_wav_file` takes the first 30 s, resamples to 44.1 kHz, duplicates mono to stereo and
   right-pads to 30 s; `normalize_wav` exists and is never called. Arrietty restates that loader.
5. **An upstream bug.** `inference_flow` with `guidance_scale <= 1` calls `encode_text(prompt,
   num_samples_per_prompt=...)`, which `encode_text` does not accept, so unguided generation raises a
   TypeError. Arrietty requires guidance above 1 rather than editing this file.
6. **The VAE.** `vae.safetensors` (624,490,208 bytes, `d73619a1…`) is TangoFlux's own serialisation of the
   Oobleck VAE, loaded strictly into `AutoencoderOobleck()`.

## Not vendored

Training scripts (`train.py`, `train_dpo.py`, the CRPO dataset tools), the CLI, the Gradio demo, the ComfyUI
nodes, notebooks and sample data. Arrietty's trainer calls `TangoFlux.forward` directly.

## Arrietty modifications

Only the documented neutral comment changes below; executable behavior is unchanged.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `tangoflux/model.py`.

## Original upstream identities of locally modified files

These immutable upstream SHA-256 identities are distinct from the current redistributed-byte pins above.

- `tangoflux/model.py`: `a03ece0437d01ad7af3632c5c4b1f36736b2120a856f727ee8b3e837dfd29003`
