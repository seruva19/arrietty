# VidMuse — upstream subset

- Upstream: https://github.com/hkust-audio/VidMuse
- Pinned revision: `1e9296e78a85c4a3f291be37a2d6de42c1d26222`
- License: CC BY-NC 4.0; retained verbatim in `LICENSE`.

This subset retains `audiocraft/models/lm.py` and
`audiocraft/models/transformer_module.py`, the released CLIP/LST video-conditioning
and MusicGen language-model implementation executed by Arrietty. The shared
AudioCraft runtime is supplied separately under `vendor/AudioCraft`. No upstream
model weights are bundled.

Arrietty changes the released generation CFG null branch from AudioCraft's
`ClassifierFreeGuidanceDropout` to `torch.zeros_like` for the raw local/global
video tensors. The upstream call expects `ConditioningAttributes` and crashes
on the tensors VidMuse passes; the zero-video branch implements its intended
unconditional visual condition. This notice and the reduced directory layout
are Arrietty additions.
